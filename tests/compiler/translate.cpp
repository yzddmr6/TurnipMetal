// SPDX-License-Identifier: BSD-2-Clause-Patent
// The compiler for the tests: bitcode and key to the header of a compiled stage and the NIR of its hardware stages, and of the vertex
// function that a mesh function comes with, each serialized behind its size. The GPU's own code, which nothing here can run, has to come out as well.
#include "../../compiler/compiler.h"
#include "../../compiler/machine_code.h"
#include "../../nir_commands.h"

#include <cstring>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"

bool tu_nir_lower_ray_queries(nir_shader *);

// Consumes the shaders.
static int64_t write(const std::vector<nir_shader *> &shaders, void *nir, size_t capacity) {
    auto *to = static_cast<uint8_t *>(nir);
    size_t written = 0;
    for (auto *s : shaders) {
        blob bytes;
        blob_init(&bytes);
        nir_serialize(&bytes, s, false);
        ralloc_free(s);
        const uint64_t length = bytes.size;
        if (written + sizeof length + length > capacity) throw compiler::Refusal("The NIR does not fit");
        memcpy(to + written, &length, sizeof length);
        memcpy(to + written + sizeof length, bytes.data, length);
        written += sizeof length + length;
        blob_finish(&bytes);
    }
    return written;
}

// What the GPU does in front of object and mesh functions and behind them: the NIR of shader::makeMeshRoom and of shader::makeMeshletDraw.
extern "C" __attribute__((visibility("default"))) int64_t meshStep(bool draws, void *nir, size_t capacity) {
    static compiler::CodeGenerator generator;
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, generator.options(), "step");
    b.shader->info.workgroup_size_variable = true;
    nir_def *record = nir_pack_64_2x32(&b, compiler::pushConstant(&b, 0, 2));
    if (draws) shader::makeMeshletDraw(&b, record, nir_channel(&b, nir_load_workgroup_id(&b), 0));
    else shader::makeMeshRoom(&b, record);
    nir_shader_gather_info(b.shader, b.impl);
    return write({b.shader}, nir, capacity);
}

// Checks the atomic lowering contract in serialized NIR. This is intentionally kept in the
// compiler test shim so Python tests can inspect the exact intrinsic emitted by Translator.
extern "C" __attribute__((visibility("default"))) int64_t inspectAtomicNIR(const void *bytes, size_t size, unsigned bits, bool shared, bool volatileAccess, unsigned barrierScope, unsigned barrierSemantics, char error[512]) try {
    static const nir_shader_compiler_options options{};
    const auto *at = static_cast<const uint8_t *>(bytes), *end = at + size;
    bool found = false, barrierFound = false;
    for (; at < end;) {
        uint64_t length;
        memcpy(&length, at, sizeof length);
        if (length > size_t(end - at) - sizeof length) throw compiler::Refusal("bad serialized NIR");
        blob_reader reader;
        blob_reader_init(&reader, at + sizeof length, length);
        nir_shader *shader = nir_deserialize(nullptr, &options, &reader);
        nir_foreach_function_impl(impl, shader) nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            auto *atomic = nir_instr_as_intrinsic(instr);
            if (atomic->intrinsic == nir_intrinsic_barrier && barrierScope) {
                const auto semantics = nir_intrinsic_memory_semantics(atomic);
                if (nir_intrinsic_memory_scope(atomic) != barrierScope || semantics == 0 ||
                    nir_intrinsic_memory_modes(atomic) != (shared ? nir_var_mem_shared : nir_var_mem_global))
                    throw compiler::Refusal("atomic ordering barrier has the wrong scope or no memory semantics");
                if (barrierSemantics && semantics == barrierSemantics) barrierFound = true;
            }
            nir_variable_mode mode;
            switch (atomic->intrinsic) {
            case nir_intrinsic_deref_atomic:
                mode = nir_src_as_deref(atomic->src[0])->modes;
                break;
            case nir_intrinsic_shared_atomic:
                mode = nir_var_mem_shared;
                break;
            case nir_intrinsic_global_atomic:
                mode = nir_var_mem_global;
                break;
            default:
                continue;
            }
            const auto expectedMode = atomic->intrinsic == nir_intrinsic_shared_atomic ? nir_var_mem_shared :
                                      atomic->intrinsic == nir_intrinsic_global_atomic ? nir_var_mem_global :
                                      (shared ? nir_var_mem_shared : nir_var_mem_global);
            const bool modeMatches = mode == expectedMode;
            if (atomic->def.bit_size != bits || !modeMatches ||
                !(nir_intrinsic_access(atomic) & (ACCESS_COHERENT | ACCESS_ATOMIC)) ||
                bool(nir_intrinsic_access(atomic) & ACCESS_VOLATILE) != volatileAccess)
                throw compiler::Refusal("atomic NIR structure does not match the expected contract");
            found = true;
        }
        ralloc_free(shader);
        at += sizeof length + length;
    }
    if (!found) throw compiler::Refusal("serialized NIR has no deref_atomic");
    if (barrierSemantics && !barrierFound) throw compiler::Refusal("serialized NIR has no matching ordering barrier");
    return 0;
} catch (const std::exception &e) {
    snprintf(error, 512, "%s", e.what());
    return -1;
}

// Returns the NIR's size, or -1 with a sentence in error.
extern "C" __attribute__((visibility("default"))) int64_t translate(const void *bitcode, size_t size, const void *libraries, size_t libraryBytes, const shader::CompileKey *key, shader::CompiledStage *stage, void *nir, size_t capacity, char error[512]) try {
    static compiler::CodeGenerator generator;
    static std::string problem;
    static auto whole = compiler::Compiler::create(problem);
    const std::span function(static_cast<const uint8_t *>(bitcode), size), more(static_cast<const uint8_t *>(libraries), libraryBytes);
    auto code = whole->compile(function, *key, more);
    if (auto *why = std::get_if<std::string>(&code)) throw compiler::Refusal(*why);
    llvm::LLVMContext context;
    const auto module = compiler::readModule(function, more, context);
    const auto entry = compiler::readEntryPoint(*module);
    memcpy(stage, std::get<0>(code).data(), sizeof *stage);
    compiler::Translator translator(entry, *module, *key, generator.options());
    translator.stage.threadgroupBytes = stage->threadgroupBytes;
    auto result = translator.run();
    if (result.vertices) result.stages.push_back(result.vertices);
    for (auto *s : result.stages) {
        nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
        if (!s->info.ray_queries) continue;
        nir_opt_ray_queries(s);                        // as tu_shader.cc does
        nir_opt_ray_query_ranges(s);
        tu_nir_lower_ray_queries(s);
    }
    return write(result.stages, nir, capacity);
} catch (const std::exception &e) {
    snprintf(error, 512, "%s", e.what());
    return -1;
}
