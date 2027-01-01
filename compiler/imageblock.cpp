// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tile functions: compute functions that a render pass runs between its draws, a threadgroup for each tile, and the imageblocks by which they
// reach the attachments there.
#include "builtins.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/CFG.h>

#include "compiler/nir/nir_format_convert.h"
#include "util/format/u_format.h"
#include "vk_format.h"

namespace compiler {

using llvm::dyn_cast;

static nir_def *loadTiles(nir_builder *b, shader::Stage stage, const shader::Arguments &arguments, uint32_t offset, unsigned words) {
    nir_def *tiles = loadRecord(b, stage, arguments.drawOffset() + offsetof(shader::PassArguments, tiles), 2);
    return loadArguments(b, nir_pack_64_2x32(b, tiles), offset, words);
}

nir_def *Translator::tileWords(uint32_t offset, unsigned words) {
    stage.arguments.readsTiles = 1;
    return loadTiles(&b, entry.stage, stage.arguments, offset, words);
}

nir_def *Translator::pixel() { return nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2)); }

nir_def *Translator::tile() {
    if (isTile()) return nir_trim_vector(&b, nir_load_workgroup_id(&b), 2);
    return nir_ushr(&b, pixel(), nir_ufind_msb(&b, tileWords(offsetof(shader::Tiles, size), 2)));       // a power of two
}

nir_def *Translator::tileMemory(nir_def *offset) {
    nir_def *at = tile(), *count = tileWords(offsetof(shader::Tiles, count), 2);
    nir_def *row = nir_iadd(&b, nir_imul(&b, nir_load_layer_id(&b), nir_channel(&b, count, 1)), nir_channel(&b, at, 1));
    nir_def *number = nir_iadd(&b, nir_imul(&b, row, nir_channel(&b, count, 0)), nir_channel(&b, at, 0));
    nir_def *place = nir_iadd(&b, nir_imul(&b, number, tileWords(offsetof(shader::Tiles, tileBytes), 1)), offset);
    return nir_iadd(&b, nir_pack_64_2x32(&b, tileWords(offsetof(shader::Tiles, threadgroupMemory), 2)), nir_u2u64(&b, place));
}

nir_def *Translator::ofPixel(uint32_t array, nir_def *at, nir_def *bytes) {
    nir_def *all = nir_imul(&b, tileWords(offsetof(shader::Tiles, size), 2), tileWords(offsetof(shader::Tiles, count), 2));
    nir_def *row = nir_iadd(&b, nir_imul(&b, nir_load_layer_id(&b), nir_channel(&b, all, 1)), nir_channel(&b, at, 1));
    nir_def *number = nir_iadd(&b, nir_imul(&b, row, nir_channel(&b, all, 0)), nir_channel(&b, at, 0));
    return nir_iadd(&b, nir_pack_64_2x32(&b, tileWords(array, 2)), nir_umul_2x32_64(&b, number, bytes));
}

// What Turnip cannot know of a tile function's grid, which is the pass. The hardware numbers the tiles that it renders at a time from zero, and
// the layers of the pass lie behind each other.
static bool readTiles(nir_builder *b, nir_intrinsic_instr *i, void *data) {
    auto &arguments = *static_cast<const shader::Arguments *>(data);
    b->cursor = nir_after_instr(&i->instr);
    auto deep = [&](nir_def *two, int depth) { return nir_vector_insert_imm(b, nir_pad_vector(b, two, 3), nir_imm_int(b, depth), 2); };
    switch (i->intrinsic) {
    case nir_intrinsic_load_workgroup_size:
        nir_def_replace(&i->def, nir_u2uN(b, deep(loadRecord(b, shader::Stage::Compute, arguments.drawOffset() + offsetof(shader::PassArguments, threads), 2), 1), i->def.bit_size));
        return true;
    case nir_intrinsic_load_num_workgroups:
        nir_def_replace(&i->def, nir_u2uN(b, deep(loadTiles(b, shader::Stage::Compute, arguments, offsetof(shader::Tiles, count), 2), 1), i->def.bit_size));
        return true;
    case nir_intrinsic_load_workgroup_id:
        nir_def_rewrite_uses_after(&i->def, deep(nir_iadd(b, nir_trim_vector(b, &i->def, 2), loadTiles(b, shader::Stage::Compute, arguments, offsetof(shader::Tiles, first), 2)), 0));
        return true;
    case nir_intrinsic_load_layer_id:
        nir_def_replace(&i->def, nir_channel(b, nir_load_workgroup_id(b), 2));
        return true;
    default: return false;
    }
}

// A tile function's quads are two threads wide and high. In that mode the hardware counts through blocks of 4 by 4 threads, or of 2 where the
// threadgroup is no multiple of 4.
nir_def *Translator::tileThread() {
    nir_def *size = nir_ushr_imm(&b, nir_load_workgroup_size(&b), 1), *at = nir_load_local_invocation_id(&b), *quad = nir_ushr_imm(&b, at, 1);
    nir_def *shift = nir_isub_imm(&b, 1, nir_iand_imm(&b, size, 1));      // of blocks, in quads
    nir_def *within = nir_iand(&b, quad, shift), *block = nir_ushr(&b, quad, shift), *blocks = nir_ushr(&b, size, shift);
    auto x = [&](nir_def *v) { return nir_channel(&b, v, 0); };
    auto y = [&](nir_def *v) { return nir_channel(&b, v, 1); };
    nir_def *index = nir_iadd(&b, nir_imul(&b, y(block), x(blocks)), x(block));
    index = nir_ior(&b, nir_ishl(&b, index, y(shift)), y(within));
    index = nir_ior(&b, nir_ishl(&b, index, x(shift)), x(within));
    return nir_ior(&b, nir_ishl_imm(&b, index, 2), nir_ior(&b, nir_ishl_imm(&b, nir_iand_imm(&b, y(at), 1), 1), nir_iand_imm(&b, x(at), 1)));
}

void Translator::placeTiles() {
    shader->info.derivative_group = DERIVATIVE_GROUP_QUADS;
    const nir_lower_compute_system_values_options withoutBase{};
    NIR_PASS(_, shader, nir_lower_compute_system_values, &withoutBase);
    NIR_PASS(_, shader, nir_shader_intrinsics_pass, readTiles, nir_metadata_control_flow, &stage.arguments);
}

// ---- implicit layouts: the attachments themselves

// All of them have to be known for the place of the first, as the colours of a sample lie side by side.
void Translator::findDrawn() {
    for (auto &function : module) {
        if (!function.getName().starts_with("air.store.implicit_imageblock")) continue;
        for (auto *user : function.users()) {
            auto *store = dyn_cast<llvm::CallInst>(user);
            const auto attachment = store ? constantOf(store->getArgOperand(1)) : std::nullopt;
            if (attachment && *attachment < 8 && key.drawnFormats[*attachment]) stage.drawsAttachments |= 1u << *attachment;
        }
    }
    stage.colorBytes = key.samples * wordsBefore(8) * 4;
}

pipe_format Translator::drawnFormat(unsigned attachment) const { return vk_format_to_pipe_format(key.drawnFormats[attachment]); }

// A texel of each takes whole words.
unsigned Translator::wordsBefore(unsigned attachment) const {
    unsigned words = 0;
    for (unsigned i = 0; i < attachment; ++i)
        if (stage.drawsAttachments >> i & 1) words += DIV_ROUND_UP(util_format_get_blocksize(drawnFormat(i)), 4);
    return words;
}

namespace {

nir_def *toBits(nir_builder *b, nir_def *x, nir_alu_type number, unsigned bits) {
    return number == nir_type_float ? nir_f2fN(b, x, bits) : number == nir_type_int ? nir_i2iN(b, x, bits) : nir_u2uN(b, x, bits);
}

// What the pass keeps of a pixel until it is drawn, see shader::Tiles: its texels, for a function to read what the attachment will hold.
class DrawnPixel {
public:
    DrawnPixel(Translator &t, nir_def *at)
        : t(t), b(&t.b), written(t.ofPixel(offsetof(shader::Tiles, colorsWritten), at, nir_imm_int(b, shader::colorsWrittenBytes(t.key.samples)))),
          colors(t.ofPixel(offsetof(shader::Tiles, colors), at, nir_imm_int(b, t.stage.colorBytes))) {}

    nir_def *attachments(nir_def *sample) const {      // that have a colour
        return nir_iand_imm(b, nir_ushr(b, nir_load_global(b, 1, 32, word(sample), .access = ACCESS_COHERENT), shift(sample)), 0xff);
    }
    void forget(nir_def *sample) const {
        nir_global_atomic(b, 32, word(sample), nir_inot(b, nir_ishl(b, nir_imm_int(b, 0xff), shift(sample))), .atomic_op = nir_atomic_op_iand);
    }
    nir_def *load(unsigned attachment, nir_def *sample) const {
        const unsigned words = t.wordsBefore(attachment + 1) - t.wordsBefore(attachment);
        return nir_format_unpack_rgba(b, nir_load_global(b, words, 32, place(attachment, sample), .access = ACCESS_COHERENT), t.drawnFormat(attachment));
    }
    void store(unsigned attachment, nir_def *samples, nir_def *color) const {
        nir_def *texel = nir_format_pack_rgba(b, t.drawnFormat(attachment), nir_pad_vec4(b, color));
        for (unsigned first = 0; first < t.key.samples; first += 4) {
            nir_def *marks = nir_imm_int(b, 0);
            for (unsigned n = first; n < std::min<unsigned>(first + 4, t.key.samples); ++n) {
                t.when(nir_test_mask(b, samples, 1u << n), [&] { nir_store_global(b, texel, place(attachment, nir_imm_int(b, n)), .access = ACCESS_COHERENT); });
                marks = nir_ior(b, marks, nir_ishl_imm(b, nir_ubitfield_extract_imm(b, samples, n, 1), 8 * (n - first) + attachment));
            }
            nir_global_atomic(b, 32, word(nir_imm_int(b, first)), marks, .atomic_op = nir_atomic_op_ior);
        }
    }

private:
    nir_def *word(nir_def *sample) const { return nir_iadd(b, written, nir_u2u64(b, nir_iand_imm(b, sample, ~3u))); }
    nir_def *shift(nir_def *sample) const { return nir_ishl_imm(b, nir_iand_imm(b, sample, 3), 3); }
    nir_def *place(unsigned attachment, nir_def *sample) const {
        nir_def *word = nir_iadd_imm(b, nir_imul_imm(b, sample, t.wordsBefore(8)), t.wordsBefore(attachment));
        return nir_iadd(b, colors, nir_u2u64(b, nir_imul_imm(b, word, 4)));
    }

    Translator &t;
    nir_builder *b;
    nir_def *written, *colors;
};

struct Texel {
    unsigned attachment;
    nir_def *at;                                       // in the pass
    nir_def *inImage(nir_builder *b) const { return nir_vec4(b, nir_channel(b, at, 0), nir_channel(b, at, 1), nir_load_layer_id(b), nir_imm_int(b, 0)); }
};
Texel texelOf(const Call &c, unsigned first) {         // the operands from there: the attachment, the coordinate in the tile
    if (!c.t.isTile()) c.refuse("is only there in a tile function of a render pass");
    const unsigned attachment = c.immediate(first);
    if (attachment > 7) c.refuse("names colour attachment " + std::to_string(attachment) + ", above Metal's limit");
    auto *b = c.b();
    nir_def *corner = nir_imul(b, c.t.tile(), c.t.tileWords(offsetof(shader::Tiles, size), 2));
    return {attachment, nir_iadd(b, corner, nir_u2u32(b, c.def(first + 1)))};
}

}  // namespace

// (attachment, coordinate, sample or colour, which of them). Each sample has a colour of its own here.
Value loadImageblock(const Call &c) {
    auto *b = c.b();
    auto *t = c.call.getType();
    const Texel texel = texelOf(c, 0);
    c.t.stage.readsAttachments |= 1u << texel.attachment;
    const auto number = c.t.numberOf(texel.attachment, t);
    nir_def *zero = nir_imm_int(b, 0), *sample = c.t.key.samples > 1 ? nir_u2u32(b, c.def(3)) : zero;
    nir_def *color = nir_image_load(b, 4, 32, nir_imm_int(b, texel.attachment), texel.inImage(b), sample, zero,
                                    .image_dim = c.t.key.samples > 1 ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D, .image_array = true,
                                    .access = c.t.key.drawnFormats[texel.attachment] ? ACCESS_NON_WRITEABLE : gl_access_qualifier(0), .dest_type = nir_alu_type(number | 32));
    if (c.t.stage.drawsAttachments >> texel.attachment & 1) {
        const DrawnPixel pixel(c.t, texel.at);
        color = c.t.choose(nir_test_mask(b, pixel.attachments(sample), 1u << texel.attachment), [&] { return pixel.load(texel.attachment, sample); }, color);
    }
    return {c.t.fit(c.t.decoded(texel.attachment, color), t)};
}

// (value, attachment, coordinate, sample or colour, which of them), or in place of the last two a mask of samples
Value storeImageblock(const Call &c) {
    auto *b = c.b();
    const Texel texel = texelOf(c, 1);
    const auto number = c.t.numberOf(texel.attachment, c.operand(0)->getType());
    c.t.stage.writesAttachments |= 1u << texel.attachment;
    nir_def *one = nir_imm_int(b, 1), *samples = c.name.contains(".mask.") ? nir_u2u32(b, c.def(3)) : c.t.key.samples > 1 ? nir_ishl(b, one, nir_u2u32(b, c.def(4))) : one;
    nir_def *zero = nir_imm_int(b, 0), *color = c.t.encoded(texel.attachment, c.def(0));
    const bool isDrawn = c.t.key.drawnFormats[texel.attachment];
    if (isDrawn || color->bit_size < 16) color = toBits(b, color, number, 32);
    if (isDrawn) {
        DrawnPixel(c.t, texel.at).store(texel.attachment, samples, color);
        return {};
    }
    c.t.when(nir_test_mask(b, samples, 1), [&] {
        nir_image_store(b, nir_imm_int(b, texel.attachment), texel.inImage(b), zero, nir_pad_vec4(b, color), zero, .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                        .access = ACCESS_NON_READABLE, .src_type = nir_alu_type(number | color->bit_size));
    });
    return {};
}

// Of a triangle over every layer of the pass. It has the argument record of the tile function, which it follows.
std::vector<nir_shader *> Translator::drawing(const nir_shader_compiler_options *options) {
    begin(MESA_SHADER_VERTEX, options);
    nir_def *corner = nir_load_vertex_id(&b);
    auto side = [&](unsigned far) { return nir_bcsel(&b, nir_ieq_imm(&b, corner, far), nir_imm_float(&b, 3), nir_imm_float(&b, -1)); };
    outputVariable(VARYING_SLOT_POS, GLSL_TYPE_FLOAT, nir_vec4(&b, side(1), side(2), nir_imm_float(&b, 0), nir_imm_float(&b, 1)));
    outputVariable(VARYING_SLOT_LAYER, GLSL_TYPE_INT, nir_load_instance_id(&b));
    std::vector<nir_shader *> stages = {end()};

    begin(MESA_SHADER_FRAGMENT, options);
    shader->info.fs.origin_upper_left = true;
    nir_def *sample = key.samples > 1 ? nir_load_sample_id(&b) : nir_imm_int(&b, 0);
    const DrawnPixel own(*this, pixel());
    nir_def *written = own.attachments(sample);
    nir_terminate_if(&b, nir_ieq_imm(&b, written, 0));
    own.forget(sample);
    for (unsigned i = 0; i < 8; ++i) {
        if (!(stage.drawsAttachments >> i & 1)) continue;
        const pipe_format format = drawnFormat(i);
        const auto number = util_format_is_pure_sint(format) ? nir_type_int : util_format_is_pure_uint(format) ? nir_type_uint : nir_type_float;
        nir_def *color = own.load(i, sample);
        if (key.colorCode(i) == shader::ColorCode::Srgb) color = decoded(i, color);     // the hardware goes through the curve again
        if (stage.drawsAttachments != 1u << i) color = nir_bcsel(&b, nir_test_mask(&b, written, 1u << i), color, ownTexel(i, number));
        outputVariable(FRAG_RESULT_DATA0 + i, nir_get_glsl_base_type_for_nir_type(nir_alu_type(number | 32)), color);
    }
    stages.push_back(end());
    return stages;
}

// ---- explicit layouts: memory for all pixels of a render pass, see shader::Tiles, or else threadgroup memory

PixelBlock::PixelBlock(Translator &t) : mode(t.inPass() ? nir_var_mem_global : nir_var_mem_shared) {
    auto *b = &t.b;
    if (t.inPass()) {
        nir_def *side = t.tileWords(offsetof(shader::Tiles, size), 2);
        for (unsigned i = 0; i < 2; ++i) size[i] = nir_channel(b, side, i);
        pixelBytes = t.tileWords(offsetof(shader::Tiles, pixelBytes), 1);
        sampleBytes = nir_ushr_imm(b, pixelBytes, util_logbase2(t.key.samples));
        rowBytes = nir_imul(b, nir_imul(b, size[0], t.tileWords(offsetof(shader::Tiles, count), 1)), pixelBytes);
        start = t.ofPixel(offsetof(shader::Tiles, imageblocks), t.isTile() ? nir_imul(b, t.tile(), side) : nir_imm_ivec2(b, 0, 0), pixelBytes);
        return;
    }
    const shader::Arguments &arguments = t.stage.arguments;
    if (!(arguments.threadgroupBuffers >> shader::imageblockMemory)) throw Refusal("The function has no imageblock with an explicit layout");
    nir_def *word = t.recordWords(arguments.threadgroupOffset(shader::imageblockMemory), 1);
    start = nir_ishl_imm(b, nir_iand_imm(b, word, 0x7ff), 4);
    for (unsigned i = 0; i < 2; ++i) size[i] = nir_iadd_imm(b, nir_ubitfield_extract_imm(b, word, 11 + 10 * i, 10), 1);
    pixelBytes = sampleBytes = nir_imm_int(b, t.stage.imageblockBytes);
    rowBytes = nir_imul(b, size[0], pixelBytes);
}

nir_def *PixelBlock::at(nir_builder *b, nir_def *place, nir_def *sample) const {
    nir_def *row = nir_imul(b, nir_channel(b, place, 1), rowBytes), *pixel = nir_imul(b, nir_channel(b, place, 0), pixelBytes);
    return nir_iadd(b, start, nir_u2uN(b, nir_iadd(b, nir_iadd(b, row, pixel), nir_imul(b, sample, sampleBytes)), start->bit_size));
}

// (coordinate, sample or colour, which of them): the address of that sample of the pixel
Value imageblockData(const Call &c) {
    auto *b = c.b();
    return {PixelBlock(c.t).at(b, nir_u2u32(b, c.def(0)), nir_u2u32(b, c.def(2)))};
}

Value imageblockSize(const Call &c) {
    const bool height = c.name == "get_imageblock_height";
    nir_def *size = c.t.isTile() ? c.t.tileWords(offsetof(shader::Tiles, size) + 4 * height, 1) : PixelBlock(c.t).size[height];
    return {c.t.fit(size, c.call.getType())};
}

// ---- slices that all threads write

// Metal has one thread write a slice of the imageblock, for all of the threadgroup:
//     threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
//     if (all(position_in_threadgroup == 0)) image.write(block.slice(...), corner);
// That is one texel after another while the other threads wait. They take a part each where the function shows that all of them are there, that
// each knows what the first would write, and that nothing changes it meanwhile.

namespace {

// Whether the threads of the threadgroup wait for each other there, and then see what any of them did to the imageblock and to images.
bool isBarrier(Translator &t, const llvm::Instruction &i) {
    auto *call = dyn_cast<llvm::CallInst>(&i);
    if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != "air.wg.barrier") return false;
    const auto [threads, memory, modes] = barrierOf({t, *call, "wg.barrier"});
    constexpr unsigned both = nir_var_mem_shared | nir_var_image;
    return threads == SCOPE_WORKGROUP && memory >= SCOPE_WORKGROUP && (modes & both) == both;
}

bool isOfImageblock(const llvm::CallInst &call) {
    auto *f = call.getCalledFunction();
    return f && llvm::is_contained({"air.imageblock_data", "air.get_imageblock_width", "air.get_imageblock_height"}, f->getName());
}

// Whether it writes memory, or reads some that the slice may go to: a texture's, or a buffer's that a texture was made from. The first thread
// read that before it wrote.
bool mayMeetTheSlice(const llvm::Instruction &i) {
    if (i.mayWriteToMemory()) return true;
    if (auto *load = dyn_cast<llvm::LoadInst>(&i)) return !llvm::is_contained({Private, Constant, Threadgroup, Imageblock}, load->getPointerAddressSpace());
    auto *call = dyn_cast<llvm::CallInst>(&i);
    return call && call->mayReadFromMemory() && !isOfImageblock(*call);
}

using Blocks = llvm::SmallPtrSet<const llvm::BasicBlock *, 8>;

// Whether nothing that may meet the slice comes behind the last barrier on any way to the end of that block.
bool settled(Translator &t, const llvm::BasicBlock *block, Blocks &seen) {
    if (!seen.insert(block).second) return true;
    for (auto &i : llvm::reverse(*block)) {
        if (isBarrier(t, i)) return true;
        if (mayMeetTheSlice(i)) return false;
    }
    return !llvm::pred_empty(block) && llvm::all_of(llvm::predecessors(block), [&](const llvm::BasicBlock *before) { return settled(t, before, seen); });
}

llvm::StringRef kindOf(const EntryPoint &entry, const llvm::Value *v) {
    for (auto &input : entry.inputs)
        if (input.argument == v) return input.kind();
    return {};
}

// Whether the first thread has nothing but zeroes there, as it is made of its place in the threadgroup. KNOWN are the answers so far.
bool isZeroForTheFirst(const EntryPoint &entry, const llvm::Value *v, llvm::SmallDenseMap<const llvm::Value *, bool> &known) {
    if (auto *constant = dyn_cast<llvm::Constant>(v)) return constant->isNullValue();
    if (llvm::isa<llvm::Argument>(v)) return llvm::is_contained({"thread_position_in_threadgroup", "thread_index_in_threadgroup"}, kindOf(entry, v));
    auto *i = dyn_cast<llvm::Instruction>(v);
    if (!i) return false;
    if (auto [found, fresh] = known.try_emplace(v, false); !fresh) return found->second;
    const auto operand = [&](unsigned n) { return isZeroForTheFirst(entry, i->getOperand(n), known); };
    bool zero = false;
    switch (i->getOpcode()) {
    case llvm::Instruction::ExtractElement: case llvm::Instruction::ZExt: case llvm::Instruction::Trunc: case llvm::Instruction::Shl: zero = operand(0); break;
    case llvm::Instruction::Or: case llvm::Instruction::Add: zero = operand(0) && operand(1); break;
    case llvm::Instruction::Mul: zero = operand(0) || operand(1); break;
    default: break;
    }
    return known[v] = zero;
}

bool isTrueForTheFirst(const EntryPoint &entry, const llvm::Value *condition) {
    if (auto *compare = dyn_cast<llvm::ICmpInst>(condition)) {
        llvm::SmallDenseMap<const llvm::Value *, bool> known;
        return compare->getPredicate() == llvm::CmpInst::ICMP_EQ && llvm::all_of(compare->operands(), [&](const llvm::Use &side) { return isZeroForTheFirst(entry, side, known); });
    }
    auto *all = dyn_cast<llvm::CallInst>(condition);
    return all && all->getCalledFunction() && all->getCalledFunction()->getName().starts_with("air.all.") && isTrueForTheFirst(entry, all->getArgOperand(0));
}

// Whether all threads of the threadgroup have the same there.
bool isCommon(const EntryPoint &entry, const llvm::Value *v, llvm::SmallPtrSetImpl<const llvm::Value *> &known) {
    if (llvm::isa<llvm::Constant>(v) || !known.insert(v).second) return true;
    if (llvm::isa<llvm::Argument>(v)) return llvm::is_contained({"buffer", "indirect_buffer", "texture", "threadgroup_position_in_grid", "threadgroups_per_grid", "threads_per_grid"}, kindOf(entry, v));
    if (auto *load = dyn_cast<llvm::LoadInst>(v)) {
        if (load->getPointerAddressSpace() != Constant) return false;
    } else if (auto *call = dyn_cast<llvm::CallInst>(v)) {
        if (!isOfImageblock(*call)) return false;
    } else if (!llvm::isa<llvm::CastInst, llvm::BinaryOperator, llvm::GetElementPtrInst, llvm::InsertElementInst, llvm::ExtractElementInst, llvm::ShuffleVectorInst>(v)) return false;
    return llvm::all_of(llvm::cast<llvm::Instruction>(v)->operands(), [&](const llvm::Use &operand) { return isCommon(entry, operand, known); });
}

}  // namespace

const llvm::CallInst *Translator::sharedSlice(const llvm::Instruction &terminator) {
    auto *branch = dyn_cast<llvm::BranchInst>(&terminator);
    if (entry.stage != shader::Stage::Compute || isTile() || !branch || !branch->isConditional() || branch->getFunction() != entry.function) return nullptr;
    const llvm::BasicBlock *here = branch->getParent(), *chosen = branch->getSuccessor(0), *after = branch->getSuccessor(1);
    if (chosen->getSinglePredecessor() != here || chosen->getSingleSuccessor() != after) return nullptr;

    const llvm::CallInst *write = nullptr;
    for (auto &i : *chosen) {
        if (!i.mayWriteToMemory()) continue;
        auto *call = dyn_cast<llvm::CallInst>(&i);
        if (write || !call || !call->getCalledFunction() || !call->getCalledFunction()->getName().starts_with("air.write_imageblock_slice_to_texture_")) return nullptr;
        write = call;
    }
    if (!write || !isTrueForTheFirst(entry, branch->getCondition())) return nullptr;

    // What the first thread alone did is in order for it. What several did is so behind a barrier.
    const bool ends = llvm::isa<llvm::ReturnInst>(after->front());
    if (!ends && !isBarrier(*this, after->front())) return nullptr;

    // All threads come to every barrier that one comes to, and to the end of the function if there is but one.
    const bool meets = !ends || llvm::count_if(*entry.function, [](const llvm::BasicBlock &block) { return llvm::succ_empty(&block); }) == 1;
    const bool fromHere = llvm::all_of(llvm::predecessors(after), [&](const llvm::BasicBlock *before) { return before == here || before == chosen; });
    if (!llvm::any_of(*here, [&](const llvm::Instruction &i) { return isBarrier(*this, i); }) && !(meets && fromHere)) return nullptr;

    Blocks seen;
    llvm::SmallPtrSet<const llvm::Value *, 16> known;
    return settled(*this, here, seen) && llvm::all_of(write->args(), [&](const llvm::Use &argument) { return isCommon(entry, argument, known); }) ? write : nullptr;
}

// What a fragment function takes of its pixel or leaves there. That may be a part of the layout, whose members have the same names.
void Translator::eachOfPixel(const Item &item, llvm::Type *t, llvm::function_ref<void(unsigned, llvm::Type *, nir_deref_instr *)> visit) {
    auto *structure = dyn_cast<llvm::StructType>(t);
    if (!structure) throw Refusal("The imageblock " + item.name() + " has a form that is not supported");
    const auto here = item.members("struct_type_info"), all = item.members(item.has("imageblock_master") ? "imageblock_master" : "struct_type_info");
    const uint32_t align = item.value("arg_type_align_size").value_or(4);
    for (auto &member : all) stage.imageblockBytes = std::max<uint32_t>(stage.imageblockBytes, llvm::alignTo(member.offset + member.bytes, align));
    stage.ordered = true;
    nir_def *place = PixelBlock(*this).at(&b, pixel(), key.samples > 1 ? nir_load_sample_id(&b) : nir_imm_int(&b, 0));
    for (auto &member : here) {
        auto found = llvm::find_if(all, [&](auto &one) { return one.name == member.name; });
        if (found == all.end()) throw Refusal("The imageblock " + item.name() + " has no member " + member.name.str());
        const unsigned index = layout.getStructLayout(structure)->getElementContainingOffset(member.offset);
        auto *type = structure->getElementType(index);
        visit(index, type, nir_build_deref_cast(&b, nir_iadd_imm(&b, place, found->offset), nir_var_mem_global, stored(type), 0));
    }
}

}  // namespace compiler
