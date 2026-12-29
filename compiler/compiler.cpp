// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "compiler.h"
#include "machine_code.h"

#include <algorithm>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/OptimizationRemarkEmitter.h>
#include <llvm/Analysis/ProfileSummaryInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/ScalarEvolutionExpressions.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/PassInstrumentation.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Transforms/Scalar/LoopUnrollPass.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Utils/LoopUtils.h>

namespace compiler {
namespace {

constexpr uint64_t kMostInstructions = 8192;

// Whether an index that only the running function knows leads into a private variable, which keeps it out of registers.
bool isVariableIndex(const llvm::Instruction &instruction) {
    auto *step = llvm::dyn_cast<llvm::GetElementPtrInst>(&instruction);
    return step && !step->hasAllConstantIndices() && llvm::isa<llvm::AllocaInst>(llvm::getUnderlyingObject(step));
}

// Count distinct private variables reached by a non-constant index. Counting variables rather than GEPs keeps partial wins when unrolling
// eliminates one private variable while duplicating a genuinely runtime-indexed lookup into another.
unsigned indexedVariables(const llvm::Module &module) {
    llvm::SmallPtrSet<const llvm::Value *, 16> seen;
    for (auto &function : module)
        for (auto &instruction : llvm::instructions(function))
            if (isVariableIndex(instruction))
                seen.insert(llvm::getUnderlyingObject(llvm::cast<llvm::GetElementPtrInst>(&instruction)));
    return seen.size();
}

uint64_t loopInstructions(const llvm::Loop *loop) {
    uint64_t count = 0;
    for (auto *block : loop->blocks()) count += block->size();
    return count;
}

void markFullUnroll(llvm::Loop *loop) {
    auto &context = loop->getHeader()->getContext();
    llvm::SmallVector<llvm::Metadata *, 4> items{nullptr};
    if (auto *existing = loop->getLoopID())
        for (unsigned i = 1; i < existing->getNumOperands(); ++i) items.push_back(existing->getOperand(i));
    items.push_back(llvm::MDNode::get(context, llvm::MDString::get(context, "llvm.loop.unroll.full")));
    auto *id = llvm::MDNode::getDistinct(context, items);
    id->replaceOperandWith(0, id);
    loop->setLoopID(id);
}

// Metal's front end marks loops for its back end to unroll, and unannotated constant-count loops indexing private variables can also exceed
// LLVM's default O2 threshold after inner loops expand. Variables indexed by such a loop's counter fit in registers only after that. NIR
// unrolls the short ones. Leaves a function alone that would grow beyond reason (MPS's recurrent networks).
void unrollLoops(llvm::Function &function) {
    llvm::ModuleAnalysisManager modules;
    llvm::FunctionAnalysisManager functions;
    modules.registerPass([] { return llvm::PassInstrumentationAnalysis(); });
    modules.registerPass([] { return llvm::ProfileSummaryAnalysis(); });
    functions.registerPass([] { return llvm::PassInstrumentationAnalysis(); });
    functions.registerPass([&] { return llvm::ModuleAnalysisManagerFunctionProxy(modules); });
    functions.registerPass([] { return llvm::DominatorTreeAnalysis(); });
    functions.registerPass([] { return llvm::LoopAnalysis(); });
    functions.registerPass([] { return llvm::AssumptionAnalysis(); });
    functions.registerPass([] { return llvm::TargetLibraryAnalysis(); });
    functions.registerPass([] { return llvm::TargetIRAnalysis(); });
    functions.registerPass([] { return llvm::ScalarEvolutionAnalysis(); });
    functions.registerPass([] { return llvm::OptimizationRemarkEmitterAnalysis(); });
    functions.registerPass([] { return llvm::AAManager(); });

    auto &loops = functions.getResult<llvm::LoopAnalysis>(function);
    auto &evolution = functions.getResult<llvm::ScalarEvolutionAnalysis>(function);
    auto estimate = [&](const llvm::SmallPtrSetImpl<const llvm::Loop *> &extra) {
        uint64_t unrolled = 0;
        for (auto &block : function) {
            uint64_t copies = 1;
            for (auto *loop = loops.getLoopFor(&block); loop; loop = loop->getParentLoop()) {
                if (llvm::hasUnrollTransformation(loop) != llvm::TM_ForcedByUser && !extra.contains(loop)) continue;
                const unsigned count = std::max(1u, evolution.getSmallConstantTripCount(loop));
                copies = copies > kMostInstructions / count ? kMostInstructions + 1 : copies * count;
            }
            const uint64_t size = block.size();
            const uint64_t added = copies > kMostInstructions / std::max<uint64_t>(1, size) ? kMostInstructions + 1 : copies * size;
            unrolled = unrolled > kMostInstructions - std::min(kMostInstructions, added) ? kMostInstructions + 1 : unrolled + added;
            if (unrolled > kMostInstructions) return unrolled;
        }
        return unrolled;
    };

    llvm::SmallPtrSet<const llvm::Loop *, 8> admitted;
    if (estimate(admitted) > kMostInstructions) return;

    llvm::SmallVector<llvm::Loop *, 8> candidates;
    llvm::SmallPtrSet<const llvm::Loop *, 8> seen;
    for (auto &instruction : llvm::instructions(function)) {
        if (!isVariableIndex(instruction)) continue;
        for (auto &operand : llvm::cast<llvm::GetElementPtrInst>(&instruction)->indices()) {
            if (llvm::isa<llvm::ConstantInt>(operand) || !evolution.isSCEVable(operand->getType())) continue;
            struct Collector {
                llvm::SmallVectorImpl<llvm::Loop *> &out;
                llvm::SmallPtrSetImpl<const llvm::Loop *> &seen;
                llvm::ScalarEvolution &evolution;
                bool follow(const llvm::SCEV *node) {
                    if (auto *rec = llvm::dyn_cast<llvm::SCEVAddRecExpr>(node)) {
                        auto *loop = const_cast<llvm::Loop *>(rec->getLoop());
                        if (llvm::hasUnrollTransformation(loop) == llvm::TM_Unspecified && evolution.getSmallConstantTripCount(loop) > 1 &&
                            seen.insert(loop).second)
                            out.push_back(loop);
                    }
                    return true;
                }
                bool isDone() const { return false; }
            } collector{candidates, seen, evolution};
            llvm::visitAll(evolution.getSCEV(operand), collector);
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](const llvm::Loop *a, const llvm::Loop *b) {
        return uint64_t(evolution.getSmallConstantTripCount(a) - 1) * loopInstructions(a) <
               uint64_t(evolution.getSmallConstantTripCount(b) - 1) * loopInstructions(b);
    });
    for (auto *loop : candidates) {
        admitted.insert(loop);
        if (estimate(admitted) <= kMostInstructions) markFullUnroll(loop);
        else admitted.erase(loop);
    }

    llvm::FunctionPassManager passes;
    passes.addPass(llvm::LoopUnrollPass(llvm::LoopUnrollOptions(2).setPartial(false).setRuntime(false).setPeeling(false)));
    passes.addPass(llvm::SROAPass(llvm::SROAOptions::PreserveCFG));
    passes.run(function, functions);
}

}  // namespace

struct Compiler::State {
    CodeGenerator generator;
};

Compiler::Compiler(std::unique_ptr<State> state) : state(std::move(state)) {}
Compiler::~Compiler() = default;

std::unique_ptr<Compiler> Compiler::create(std::string &error) try {
    return std::unique_ptr<Compiler>(new Compiler(std::make_unique<State>()));
} catch (const std::exception &e) {
    error = e.what();
    return nullptr;
}

std::variant<std::vector<uint8_t>, std::string> Compiler::compile(std::span<const uint8_t> bitcode, const shader::CompileKey &key,
                                                                  std::span<const uint8_t> libraries, std::string &name) try {
    llvm::LLVMContext context;
    auto module = readModule(bitcode, libraries, context);
    EntryPoint entry = readEntryPoint(*module, name);
    if (entry.stage != key.stage) return "The function is not of the stage its key names";
    if (key.codedTextures && key.stage != shader::Stage::Fragment && key.stage != shader::Stage::Compute)
        return "Textures of video or BGR10_XR are supported only in fragment functions and kernels";
    if (entry.patchVertices != key.tessellation.vertices) return "The function is not made for the pipeline's patches";

    struct Reply {
        std::vector<uint8_t> bytes;
        unsigned privateAccesses;
    };
    shader::CompileKey dispatched = key;               // by an encoder
    if (key.stage == shader::Stage::Compute) dispatched.takesCommands = 0;
    auto translate = [&](llvm::Module &ir, const EntryPoint &point) {
        auto [stages, vertices, stage] = Translator(point, ir, dispatched, state->generator.options()).run();
        Reply reply{std::vector<uint8_t>(sizeof stage)};
        reply.privateAccesses = state->generator.generate(std::move(stages), dispatched, point.maxTotalThreads, stage, reply.bytes);
        if (vertices) {
            shader::CompileKey drawn = dispatched;
            drawn.takesCommands = 1;                   // each of its draws is a command
            shader::CompiledStage taken{};
            state->generator.generate({vertices}, drawn, 0, taken, reply.bytes);
            stage.codeBytes[1] = taken.codeBytes[0];
        }
        memcpy(reply.bytes.data(), &stage, sizeof stage);
        return reply;
    };
    Reply reply = translate(*module, entry);
    if (const unsigned before = reply.privateAccesses ? indexedVariables(*module) : 0) {
        auto retry = readModule(bitcode, libraries, context);
        std::string retryName;
        const EntryPoint retryEntry = readEntryPoint(*retry, retryName);
        for (auto &function : *retry)
            if (!function.isDeclaration()) unrollLoops(function);
        if (indexedVariables(*retry) < before)
            if (Reply unrolled = translate(*retry, retryEntry); unrolled.privateAccesses < reply.privateAccesses) {
                module = std::move(retry);
                entry = retryEntry;
                reply = std::move(unrolled);
            }
    }
    if (dispatched != key) {                           // the kernel once more, for commands
        shader::CompiledStage stage;
        memcpy(&stage, reply.bytes.data(), sizeof stage);
        Translator translator(entry, *module, key, state->generator.options());
        translator.stage.threadgroupBytes = stage.threadgroupBytes;
        auto [stages, vertices, taken] = translator.run();
        state->generator.generate(std::move(stages), key, stage.maxTotalThreads, taken, reply.bytes);
        stage.key = key;
        stage.maxTotalThreads = taken.maxTotalThreads;
        stage.codeBytes[1] = taken.codeBytes[0];
        memcpy(reply.bytes.data(), &stage, sizeof stage);
    }
    return std::move(reply.bytes);
} catch (const std::exception &e) {
    return std::string(e.what());
}

}  // namespace compiler
