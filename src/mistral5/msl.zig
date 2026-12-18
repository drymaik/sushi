//! Pure MSL kernel sources and descriptors for Mistral 5 (`gen-metallib` leaf).
//! Imports ONLY `std`, `../tensor/metallib_custom.zig`, and `../kernels/fast8_dense_msl.zig`.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const fast8_msl = @import("../kernels/fast8_dense_msl.zig");

pub fn input(name: []const u8, dt: custom.Dtype) custom.InputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}
pub fn output(name: []const u8, dt: custom.Dtype) custom.OutputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

pub const mlp = struct {
    // Extend the packed Fast8 signs through the widest dense FFN.
    const extra_signs = blk: {
        @setEvalBranchQuota(1000000);
        var words: [(16896 - 8192) / 32 * 12]u8 = undefined;
        for (0..words.len / 12) |i| {
            var bits: u32 = 0;
            for (0..32) |j| {
                var rng = std.Random.SplitMix64.init(8192 + i * 32 + j);
                bits |= @as(u32, @intCast(rng.next() & 1)) << @intCast(j);
            }
            _ = std.fmt.bufPrint(words[i * 12 ..][0..12], "0x{x:0>8}u,", .{bits}) catch unreachable;
        }
        break :blk words;
    };

    // Match the BF16 store/load boundary of the separate Fast8 dispatch.
    pub const rotation_header = if (custom.is_codegen) fast8_msl.HAD128_HEADER ++ "\nconstant uint extra_signs[] = {" ++ extra_signs ++ "};\n" ++
        \\static inline bfloat4 rotate_bf16(bfloat4 raw, uint col, ushort lane) {
        \\  float4 v;
        \\  if (col < 16896u) {
        \\    uint bits = (col < 8192u ? fast8_signs[col >> 5] : extra_signs[(col-8192u) >> 5]) >> (col & 31u);
        \\    ushort4 signs = (ushort4(bits) << ushort4(15,14,13,12)) & ushort4(0x8000);
        \\    v = float4(as_type<bfloat4>(as_type<ushort4>(raw) ^ signs));
        \\  } else {
        \\    v = float4(raw);
        \\    #pragma unroll
        \\    for (uint i=0; i<4; ++i) v[i] *= sm64_sign_f32(col+i);
        \\  }
        \\  return bfloat4(fwht128_f32(v, lane));
        \\}
    else "";

    pub const activation_source =
        \\const uint i = thread_position_in_grid.x;
        \\const float sc = as_type<float>(CLAMP);
        \\if (ROTATE) {
        \\  const uint off = thread_position_in_grid.y * threads_per_grid.x + i;
        \\  float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[off]);
        \\  float4 c = sc * precise::tanh(v / sc);
        \\  bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
        \\  reinterpret_cast<device bfloat4*>(out)[off] = rotate_bf16(raw, i*4, thread_index_in_simdgroup);
        \\} else {
        \\  const float c = sc * precise::tanh(float(x[i]) / sc);
        \\  out[i] = bfloat16_t(c < 0.0f ? 0.0f : c*c);
        \\}
    ;
    pub const specs: []const custom.KernelSpec = &.{
        .{
            .header = rotation_header,
            .name = "sushi_m5_relu2",
            .source = activation_source,
            .inputs = &.{input("x", .bfloat16)},
            .outputs = &.{output("out", .bfloat16)},
            .params = &.{ .{ .name = "ROTATE", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) } },
        },
        .{
            .name = "sushi_m5_split_qkv",
            .inputs = &.{input("x", .bfloat16)},
            .outputs = &.{ output("q", .bfloat16), output("k", .bfloat16), output("v", .bfloat16) },
            .params = &.{.{ .name = "Q4", .kind = .fc_int }},
            .source =
            \\const uint c = thread_position_in_grid.x;
            \\const size_t t = thread_position_in_grid.y;
            \\const ushort4 value = reinterpret_cast<const device ushort4*>(x)[t*(Q4+128)+c];
            \\if (c < uint(Q4)) reinterpret_cast<device ushort4*>(q)[t*Q4+c] = value;
            \\else if (c < uint(Q4)+64) reinterpret_cast<device ushort4*>(k)[t*64+c-Q4] = value;
            \\else reinterpret_cast<device ushort4*>(v)[t*64+c-Q4-64] = value;
            ,
        },
    };
};

pub const lossless = struct {
    const decoder_header =
        \\struct M5Meta { uint base,mode,roff,lo,hi; uchar4 table; };
        \\#define M5_META M5Meta{bases[e],uint(modes[e]),row_off[e],esc_off[e],esc_off[e+1],reinterpret_cast<const device uchar4*>(lut)[e]}
        \\inline uchar m5_decode_ue8m0_scale_hoisted(M5Meta meta,uint idx,uint pad,uint origin,
        \\    const device uchar *raw,const device uchar *codes,const device uint *esc_idx,const device uchar *esc_val){
        \\    if(!meta.mode) return raw[size_t(meta.base)+idx];
        \\    // FoR pads rows to bytes but escapes use unpadded keys.
        \\    uint j=idx+pad;
        \\    uint code=(codes[size_t(meta.base)+(j>>2)]>>((j&3)*2))&3;
        \\    if(code!=3) return meta.mode==1?meta.table[code]:uchar(origin+code);
        \\    uint lo=meta.lo,hi=meta.hi;
        \\    while(lo<hi){
        \\        uint mid=lo+((hi-lo)>>1);
        \\        if(esc_idx[mid]<idx) lo=mid+1; else hi=mid;
        \\    }
        \\    return esc_val[lo];
        \\}
        \\#define M5_SCALE(r,k) m5_decode_ue8m0_scale_hoisted(meta,(r)*blocks+(k),padding,origin,raw,codes,esc_idx,esc_val)
        \\inline float m5_scale(uchar v){
        \\    return as_type<float>(v?uint(v)<<23:0x00400000u);
        \\}
    ;
    pub const scale_header = decoder_header ++ "\n" ++ fp4_header;
    pub const fp4_header =
        \\constant float m5_fp4[16]={0,0.5,1,1.5,2,3,4,6,-0.0,-0.5,-1,-1.5,-2,-3,-4,-6};
        \\inline float m5_act(float v,float limit){
        \\    float c=float(bfloat16_t(limit*precise::tanh(float(bfloat16_t(v))/limit)));
        \\    return c<0?0:float(bfloat16_t(c*c));
        \\}
    ;

    // Four packed bytes per lane cover K=256. Shuffle back to the original
    // pair-to-lane mapping so both banks keep the scalar FP32 reduction order.
    pub fn decodeBody(comptime scale_load: []const u8) []const u8 {
        return
        \\float2 sum=0;
        \\for(uint b=0;b<blocks;b+=8){
        \\    uint available=min(8u,blocks-b);
        \\    uint2 packed=0,exponent=0;
        \\    #pragma unroll
        \\    for(uint c=0;c<2;c++){
        \\        uint row=min(col+c,N-1);
        \\        if(lane<available*4)
        \\            packed[c]=as_type<uint>(reinterpret_cast<const device uchar4*>(w+bank+size_t(row)*(K/2)+b*16)[lane]);
        \\        if(lane<available){
        ++ "\n" ++ scale_load ++ "\n" ++
            \\        }
            \\    }
            \\    #pragma unroll
            \\    for(uint i=0;i<4;i++){
            \\        uint block=2*i+lane/16;
            \\        uint2 pair=(simd_shuffle(packed,ushort(8*i+lane/4))>>((lane&3)*8))&255u;
            \\        uint2 exp8=simd_shuffle(exponent,ushort(block));
            \\        float2 sw=as_type<float2>(select(exp8<<23,uint2(0x00400000u),exp8==0));
            \\        if(block<available){
            \\            float4 v=reinterpret_cast<const device float4*>(x+a)[b*8+i*16+lane/2];
            \\            float2 act=(lane&1)?v.zw:v.xy;
            \\            sum+=float2(m5_fp4[pair.x&15],m5_fp4[pair.y&15])*sw*act.x;
            \\            sum+=float2(m5_fp4[pair.x>>4],m5_fp4[pair.y>>4])*sw*act.y;
            \\        }
            \\    }
            \\}
            \\float2 y=simd_sum(sum);
            \\if(lane==0){
            \\    out[dst+col]=fuse?m5_act(y.x,as_type<float>(CLAMP)):y.x;
            \\    if(col+1<N) out[dst+col+1]=fuse?m5_act(y.y,as_type<float>(CLAMP)):y.y;
            \\}
        ;
    }

    const group_source =
        \\threadgroup uint keys[128],prefix[4];
        \\uint t=thread_index_in_threadgroup,sg=simdgroup_index_in_threadgroup;
        \\uint count=uint(COUNT),e=t<count?ids[t]:0;
        \\keys[t]=e;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\// Every fourth occurrence leads a group. Compact leaders in slot order.
        \\uint rank=0;
        \\for(uint i=0;i<t && i<count;i++) rank+=uint(keys[i]==e);
        \\uint lead=uint(t<count && (rank&3)==0);
        \\uint g=simd_prefix_exclusive_sum(lead);
        \\uint total=simd_sum(lead);
        \\if(thread_index_in_simdgroup==0) prefix[sg]=total;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint used=0;
        \\for(uint i=0;i<4;i++){
        \\    if(i<sg) g+=prefix[i];
        \\    used+=prefix[i];
        \\}
        \\if(t>=used && t<count) groups[6*t+1]=0;
        \\if(!lead) return;
        \\uint4 slots=uint4(t);
        \\uint ns=1;
        \\for(uint i=t+1;i<count && ns<4;i++) if(keys[i]==e) slots[ns++]=i;
        \\groups[6*g]=e;
        \\groups[6*g+1]=ns;
        \\for(uint i=0;i<4;i++) groups[6*g+2+i]=slots[i];
    ;

    pub const decode_source =
        \\uint slot=threadgroup_position_in_grid.y;
        \\uint e=ids[slot],ns=1;
        \\uint4 slots=uint4(slot);
        \\constexpr uint width=1;
    ++ "\n" ++ projection_body;

    const grouped_source =
        \\uint g=6*threadgroup_position_in_grid.y,ns=groups[g+1];
        \\if(!ns) return;
        \\uint e=groups[g];
        \\// groupSmall compacts at most 128 routes.
        \\uchar4 slots=uchar4(uint4(groups[g+2],groups[g+3],groups[g+4],groups[g+5]));
        \\constexpr uint width=4;
    ++ "\n" ++ projection_body;

    const projection_body =
        \\uint lane=thread_index_in_simdgroup,tile=8*threadgroup_position_in_grid.x;
        \\uint N=FUSE_ACT?expert_h[e]:uint(L),K=FUSE_ACT?uint(L):expert_h[e],blocks=K/32;
        \\if(tile>=N) return;
        \\// W1 shares each activation load across two rows per half SIMD.
        \\uint lanes=FUSE_ACT?16:32;
        \\uint col=tile+2*((32/lanes)*simdgroup_index_in_threadgroup+lane/lanes);
        \\using X4 = metal::vec<metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>,4>;
        \\size_t bank=size_t(offs16[e])*16;
        \\M5Meta meta=M5_META;
        \\float2 sum[width]={};
        \\#pragma clang loop unroll(disable)
        \\for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\    uint4 words[2];
        \\    float sw[2];
        \\    #pragma unroll
        \\    for(uint c=0;c<2;c++){
        \\        uint row=min(col+c,N-1);
        \\        words[c]=reinterpret_cast<const device uint4*>(w+bank)[row*blocks+b];
        \\        uint padding=meta.mode==2?row*((4-blocks%4)%4):0;
        \\        uint origin=meta.mode==2?row_base[meta.roff+row]:0;
        \\        sw[c]=m5_scale(M5_SCALE(row,b));
        \\    }
        \\    #pragma clang loop unroll(disable)
        \\    for(uint j=0;j<4;j++){
        \\        float4 lo[2],hi[2];
        \\        #pragma unroll
        \\        for(uint c=0;c<2;c++){
        \\            uint v=words[c].x;
        \\            words[c]=words[c].yzwx;
        \\            #pragma unroll
        \\            for(uint i=0;i<4;i++){
        \\                lo[c][i]=m5_fp4[(v>>(4*i))&15];
        \\                hi[c][i]=m5_fp4[(v>>(16+4*i))&15];
        \\            }
        \\        }
        \\        #pragma unroll
        \\        for(uint s=0;s<width;s++) if(s<ns){
        \\            size_t off=FUSE_ACT?size_t(slots[s]/uint(TOPK))*K:size_t(slots[s])*uint(PITCH);
        \\            const device X4 *act=reinterpret_cast<const device X4*>(x+off)+8*b+2*j;
        \\            float4 a=float4(act[0]),d=float4(act[1]);
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++)
        \\                sum[s][c]=fma(dot(lo[c],a)+dot(hi[c],d),sw[c],sum[s][c]);
        \\        }
        \\    }
        \\}
        \\#pragma unroll
        \\for(uint s=0;s<width;s++) if(s<ns){
        \\    float2 y=sum[s];
        \\    if(FUSE_ACT){
        \\        #pragma unroll
        \\        for(ushort i=8;i;i>>=1) y+=simd_shuffle_xor(y,i);
        \\    } else y=simd_sum(y);
        \\    size_t dst=size_t(slots[s])*(FUSE_ACT?uint(PITCH):N);
        \\    if(lane%lanes==0){
        \\        #pragma unroll
        \\        for(uint c=0;c<2;c++) if(col+c<N)
        \\            out[dst+col+c]=FUSE_ACT?m5_act(y[c],as_type<float>(CLAMP)):y[c];
        \\    }
        \\}
    ;

    pub const quant_source =
        \\uint i=thread_position_in_grid.x;
        \\float v=float(x[i]);
        \\float sx=precise::divide(simd_max(abs(v)),127.0f);
        \\q[i]=sx==0 ? 0 : int8_t(rint(clamp(precise::divide(v,sx),-127.0f,127.0f)));
        \\if(thread_index_in_simdgroup==0) scales[i/32]=sx;
    ;

    // One histogram per batch. A flattened slot encodes both token and rank.
    // Only bucket placement uses atomics. Both projections reuse the same permutation.
    pub const sort_source =
        \\threadgroup atomic_uint cursor[512];
        \\threadgroup uint2 totals[17];
        \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
        \\uint capacity=min(count,(count+63)/64+uint(EXPERTS)-1);
        \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=e;i<count;i+=512)
        \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
        \\uint2 size=uint2(n,(n+63)/64);
        \\uint2 base=simd_prefix_exclusive_sum(size);
        \\if(lane==31) totals[sg]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<sg;i++) base+=totals[i];
        \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
        \\for(uint j=0;j<size.y;j++){
        \\    uint i=3*(base.y+j);
        \\    windows[i]=e;
        \\    windows[i+1]=base.x+64*j;
        \\    windows[i+2]=min(64u,n-64*j);
        \\}
        \\if(e==511) totals[16]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
        \\for(uint i=e;i<count;i+=512){
        \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\    slots[pos]=i;
        \\}
    ;

    const nax_header = decoder_header ++ "\n" ++
        \\using namespace mpp::tensor_ops;
        \\constant int8_t MXFP4_I8_LUT[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        \\inline uint unpack4(ushort v){
        \\    return as_type<uint>(char4(MXFP4_I8_LUT[v&15],MXFP4_I8_LUT[(v>>4)&15],
        \\                               MXFP4_I8_LUT[(v>>8)&15],MXFP4_I8_LUT[v>>12]));
        \\}
        \\inline float4 weight_scale(uchar4 e){
        \\    return as_type<float4>(select(uint4(e)<<23,uint4(0x00400000u),uint4(e)==0));
        \\}
        \\inline float4 relu2(float4 v,float limit){
        \\    float4 c=limit*precise::tanh(float4(bfloat4(v))/limit);
        \\    float4 r=max(float4(bfloat4(c)),0.0f);
        \\    return float4(bfloat4(r*r));
        \\}
    ;

    // Each SIMD group computes two 16x16 MPP tiles. Each K=32 dot is bounded by
    // 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
    // activation scales, so combining their integer sums would lose precision.
    pub const nax_source =
        \\uint win=threadgroup_position_in_grid.y*3, live=windows[win+2];
        \\if(!live) return;
        \\uint start=windows[win+1], e=windows[win];
        \\uint N=FUSE_ACT?expert_h[e]:uint(L), K=FUSE_ACT?uint(L):expert_h[e], blocks=K/32;
        \\uint stride=FUSE_ACT?K:uint(PITCH);
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
        \\uint m=(sg>>1)*16, row=m+oy;
        \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
        \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
        \\if(tile>=N) return;
        \\size_t bank=size_t(offs16[e])*16;
        \\alignas(8) threadgroup uint2 bT_tg[2][8][2][16];
        \\alignas(4) threadgroup uchar exps[2][64];
        \\constexpr auto desc=matmul2d_descriptor(16,16,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\float4 acc[4]={};
        \\M5Meta meta=M5_META;
        \\uint scale_row=tile+(sg&1)*32+lane;
        \\uint padding=meta.mode==2?scale_row*((4-blocks%4)%4):0;
        \\uint origin=sg<4 && blocks && meta.mode==2 && scale_row<N?row_base[meta.roff+scale_row]:0;
        \\uint wr=tile+sg*8+oy;
        \\uint dst=oy%4+(lane&1)*4+(oy&4)*2;
        \\uint part=(sg>>1)+((lane&8)>>1);
        \\for(uint k=0;k<blocks;k+=2){
        \\    // Adjacent lanes load the same eight bytes of successive blocks.
        \\    uint block=k+(lane&1);
        \\    size_t p=bank+size_t(wr)*(K/2)+block*16+(lane&8);
        \\    uint2 pair=wr<N && block<blocks?*(const device uint2*)(w+p):uint2(0);
        \\    // Exchange the inner words to keep both threadgroup stores contiguous.
        \\    uint other=simd_shuffle_xor((lane&1)?pair.x:pair.y,1);
        \\    uint2 words=(lane&1)?uint2(other,pair.y):uint2(pair.x,other);
        \\    if(k) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    #pragma clang loop unroll(full)
        \\    for(uint h=0;h<2;h++){
        \\        uint word=words[h];
        \\        bT_tg[h][part][sg&1][dst]=uint2(unpack4(ushort(word)),unpack4(ushort(word>>16)));
        \\    }
        \\    if(sg<4 && scale_row<N && k+(sg>>1)<blocks)
        \\        exps[sg>>1][(sg&1)*32+lane]=M5_SCALE(scale_row,k+(sg>>1));
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(m>=live || tile+(sg&1)*32>=N) continue;
        \\    #pragma clang loop unroll(full)
        \\    for(uint t=0;t<2;t++){
        \\        if(k+t>=blocks) break;
        \\        auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();
        \\        thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;
        \\        const device int8_t *x0=x+size_t(a0)*stride+(k+t)*32+ox;
        \\        const device int8_t *x1=x+size_t(a1)*stride+(k+t)*32+ox;
        \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
        \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
        \\        float s0=0.5f*xs[size_t(a0)*(stride/32)+k+t], s1=0.5f*xs[size_t(a1)*(stride/32)+k+t];
        \\        #pragma clang loop unroll(disable)
        \\        for(uint j=0;j<2;j++){
        \\            #pragma clang loop unroll(full)
        \\            for(uint h=0;h<4;h++) bp[h]=bT_tg[t][(h>>1)*4+(sg&1)*2+j][h&1][lane>>1][lane&1];
        \\            op.run(left,right,c);
        \\            float4 sw=weight_scale(*(threadgroup uchar4*)(exps[t]+col+16*j));
        \\            #pragma clang loop unroll(full)
        \\            for(uint i=0;i<4;i++){
        \\                // Rotate twice per K block to keep both tiles in registers.
        \\                float u=fma(float(c[i]),s0*sw[i],acc[0][i]);
        \\                float v=fma(float(c[4+i]),s1*sw[i],acc[1][i]);
        \\                acc[0][i]=acc[2][i]; acc[1][i]=acc[3][i];
        \\                acc[2][i]=u; acc[3][i]=v;
        \\            }
        \\        }
        \\    }
        \\}
        \\if(m>=live || tile+(sg&1)*32>=N) return;
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<2;j++){
        \\    uint r=row+j*8;
        \\    float4 lo=acc[j], hi=acc[j+2];
        \\    if(FUSE_ACT){
        \\        lo=relu2(lo,as_type<float>(CLAMP));
        \\        hi=relu2(hi,as_type<float>(CLAMP));
        \\        float4 v=max(lo,hi);
        \\        float peak=max(max(v.x,v.y),max(v.z,v.w));
        \\        peak=max(peak,simd_shuffle_xor(peak,1));
        \\        peak=max(peak,simd_shuffle_xor(peak,8));
        \\        float sx=precise::divide(peak,127.0f);
        \\        if(r<live){
        \\            size_t off=size_t(start+r)*uint(PITCH)+tile+col;
        \\            if(ox==0) qs[off/32]=sx;
        \\            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));
        \\        }
        \\    }else if(r<live){
        \\        size_t off=size_t(slots[start+r])*N+tile+col;
        \\        *(device float4*)(pairs+off)=lo;
        \\        *(device float4*)(pairs+off+16)=hi;
        \\    }
        \\}
    ;

    pub const mix_source =
        \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
        \\float sum=0;
        \\for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*uint(TOPK)+k],pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
        \\out[i]=sum;
    ;

    // Eight sorted rows by 32 columns per SIMD group. Keep the exponent
    // outside the half matrix so UE8M0 is applied to the FP32 block sum.
    pub const smat_source =
        \\uint win=3*threadgroup_position_in_grid.y,live=windows[win+2];
        \\uint m=8*simdgroup_index_in_threadgroup;
        \\if(m>=live) return;
        \\uint e=windows[win],start=windows[win+1], tile=32*threadgroup_position_in_grid.x;
        \\uint N=FUSE_ACT?expert_h[e]:uint(L), K=FUSE_ACT?uint(L):expert_h[e], blocks=K/32;
        \\if(tile>=N) return;
        \\uint lane=thread_index_in_simdgroup;
        \\uint i=((lane>>2)&4)+((lane>>1)&3),j=((lane>>1)&4)+2*(lane&1);
        \\uint r=start+min(m+i,live-1);
        \\size_t a=FUSE_ACT?size_t(slots[r]/uint(TOPK))*K:size_t(r)*uint(PITCH);
        \\size_t bank=size_t(offs16[e])*16;
        \\float2 acc[4]={};
        \\M5Meta meta=M5_META;
        \\uint scale_row=tile+lane;
        \\uint padding=meta.mode==2?scale_row*((4-blocks%4)%4):0;
        \\uint origin=blocks && meta.mode==2 && scale_row<N?row_base[meta.roff+scale_row]:0;
        \\for(uint k=0;k<blocks;k++){
        \\    float sw=m5_scale(M5_SCALE(tile+lane,k));
        \\    simdgroup_matrix<half,8,8> left[4];
        \\    for(uint u=0;u<4;u++){
        \\        size_t p=a+k*32+8*u+j;
        \\        left[u].thread_elements()[0]=half(x[p]);
        \\        left[u].thread_elements()[1]=half(x[p+1]);
        \\    }
        \\    for(uint v=0;v<4;v++){
        \\        uint col=tile+v*8+j;
        \\        simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        \\        for(uint u=0;u<4;u++){
        \\            simdgroup_matrix<half,8,8> right;
        \\            size_t p=bank+size_t(col)*(K/2)+16*k+4*u+i/2;
        \\            right.thread_elements()[0]=half(m5_fp4[(w[p]>>((i&1)*4))&15]);
        \\            right.thread_elements()[1]=half(m5_fp4[(w[p+K/2]>>((i&1)*4))&15]);
        \\            simdgroup_multiply_accumulate(sum,left[u],right,sum);
        \\        }
        \\        float2 scales=float2(simd_shuffle(sw,ushort(v*8+j)),simd_shuffle(sw,ushort(v*8+j+1)));
        \\        acc[v]=fma(float2(sum.thread_elements()[0],sum.thread_elements()[1]),scales,acc[v]);
        \\    }
        \\}
        \\if(m+i<live){
        \\    size_t dst=FUSE_ACT?size_t(r)*uint(PITCH):size_t(slots[r])*N;
        \\    for(uint v=0;v<4;v++) for(uint t=0;t<2;t++){
        \\        float y=acc[v][t];
        \\        out[dst+tile+8*v+j+t]=FUSE_ACT?m5_act(y,as_type<float>(CLAMP)):y;
        \\    }
        \\}
    ;

    pub const bank_inputs = [_]custom.InputSlot{
        input("expert_h", .uint32), input("w", .uint8),        input("offs16", .uint32),  input("bases", .uint32),
        input("raw", .uint8),       input("codes", .uint8),    input("modes", .uint8),    input("lut", .uint8),
        input("row_base", .uint8),  input("row_off", .uint32), input("esc_off", .uint32), input("esc_idx", .uint32),
        input("esc_val", .uint8),
    };
    const params: @FieldType(custom.KernelSpec, "params") = &.{
        .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int },
        .{ .name = "L", .kind = .fc_int },    .{ .name = "PITCH", .kind = .fc_int },
    };

    const decode_x: custom.InputSlot = .{ .name = "x", .ty = .{ .param = "X" } };
    const decode_params = params ++ &[_]custom.ParamSpec{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }};

    pub const specs: []const custom.KernelSpec = &.{
        .{
            .name = "m5_mxfp4_ragged_decode",
            .header = scale_header,
            .source = decode_source,
            .inputs = &(bank_inputs ++ .{ decode_x, input("ids", .uint32) }),
            .outputs = &.{output("out", .float32)},
            .params = decode_params,
        },
        .{
            .name = "m5_mxfp4_ragged_nax_i8_gemm",
            .header = nax_header,
            .source = nax_source,
            .nax = true,
            .inputs = &(bank_inputs ++ .{ input("x", .int8), input("xs", .float32), input("slots", .uint32), input("windows", .uint32) }),
            .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
            .params = params,
        },
        .{
            .name = "m5_mxfp4_ragged_smat_gemm",
            .header = scale_header,
            .source = smat_source,
            .inputs = &(bank_inputs ++ .{ input("x", .float32), input("slots", .uint32), input("windows", .uint32) }),
            .outputs = &.{output("out", .float32)},
            .params = params,
        },
        .{
            .name = "m5_mxfp4_ragged_quant_act_i8",
            .source = quant_source,
            .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
            .outputs = &.{ output("q", .int8), output("scales", .float32) },
            .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
        },
        .{
            .name = "m5_mxfp4_ragged_sort_routes",
            .source = sort_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
            .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_ragged_mix",
            .source = mix_source,
            .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
            .outputs = &.{output("out", .float32)},
            .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_group_small",
            .source = group_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{output("groups", .uint32)},
            .params = &.{.{ .name = "COUNT", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_ragged_decode_grouped",
            .header = scale_header,
            .source = grouped_source,
            .inputs = &(bank_inputs ++ .{ decode_x, input("groups", .uint32) }),
            .outputs = &.{output("out", .float32)},
            .params = decode_params,
        },
    };
};

pub const shortlist = struct {
    const pickBody =
        \\threadgroup float partial[8];
        \\threadgroup uint winners[8];
        \\float best=-INFINITY;
        \\uint id=0xffffffffu;
        \\for(uint i=t;i<n;i+=256){
        \\    float z=scores[i];
        \\    uint v=MAPPED?ids[i]:i;
        \\    if(z>best || (z==best && v<id)){best=z;id=v;}
        \\}
        \\float high=simd_max(best);
        \\uint win=simd_min(best==high?id:0xffffffffu);
        \\if(l==0){partial[sg]=high;winners[sg]=win;}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float local=partial[l&7];
        \\float peak=simd_max(local);
        \\uint chosen=simd_min(local==peak?winners[l&7]:0xffffffffu);
        \\float sum=0.f;
        \\for(uint i=t;i<n;i+=256) sum+=exp(scores[i]-peak);
        \\sum=simd_sum(sum);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(l==0) partial[sg]=sum;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0){
        \\    float total=simd_sum(l<8?partial[l]:0.f);
        \\    if(l==0){
        \\        token[0]=chosen;
        \\        float logit=clamp(-log(max(total-1.0f,1e-6f)),-12.0f,12.0f);
        \\        confidence[0]=logit;
        \\    }
        \\}
    ;
    const scalar = [_]custom.KernelSpec{
        .{
            .name = "sushi_m5_build_coarse2",
            .inputs = &.{ input("w", .int8), input("sc", .float16) },
            .outputs = &.{ output("codes", .uint32), output("scales", .float16) },
            .params = &.{},
            .source =
            \\const uint v=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup;
            \\const uint d=w_shape[1], n=w_shape[0];
            \\float sum=0.f;
            \\for(uint j=0;j<d/32;j++){
            \\    float z=float(w[v*d+32*j+l])*float(sc[(j/4)*n+v]);
            \\    sum+=abs(z);
            \\    uint word=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
            \\    if(l==0) codes[v*(d/32)+j]=word;
            \\}
            \\float mean=simd_sum(sum)/float(d);
            \\if(l==0) scales[v]=half(mean);
            ,
        },
        .{
            .name = "sushi_m5_coarse2_topk",
            .inputs = &.{ input("x", .bfloat16), input("codes", .uint32), input("scales", .float16) },
            .outputs = &.{output("ids", .uint32)},
            .params = &.{},
            .source =
            \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
            \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x;
            \\threadgroup uint4 signs[64], high[64];
            \\threadgroup float peaks[4];
            \\threadgroup uint winners[4];
            \\float sum=0.f;
            \\for(uint j=sg;j<width;j+=4) sum+=abs(float(x[32*j+l]));
            \\sum=simd_sum(sum);
            \\if(l==0) peaks[sg]=sum;
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\const float thr=(peaks[0]+peaks[1]+peaks[2]+peaks[3])*(0.7979f/float(32*width));
            \\for(uint j=sg;j<width;j+=4){
            \\    float z=float(x[32*j+l]);
            \\    uint s=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
            \\    uint h=uint(static_cast<simd_vote::vote_t>(simd_ballot(abs(z)>=thr)));
            \\    if(l==0){
            \\        ((threadgroup uint*)signs)[j]=s;
            \\        ((threadgroup uint*)high)[j]=h;
            \\    }
            \\}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\// Center before applying each row's scale, including an odd high-bit count.
            \\uint extra=0;
            \\for(uint j=l;j<width;j+=32) extra+=popcount(((threadgroup uint*)high)[j]);
            \\const int bias=int(32*width+simd_sum(extra));
            \\float best=-INFINITY;
            \\uint id=0xffffffffu;
            \\// Up to 8192 features fit in two uint4 loads per lane. Keep both planes live across rows.
            \\const uint n=codes_shape[0], k=width/4;
            \\const device uint4* W=(const device uint4*)codes;
            \\uint4 s0=0,h0=0,s1=0,h1=0;
            \\if(l<k){s0=signs[l];h0=high[l];}
            \\if(l+32<k){s1=signs[l+32];h1=high[l+32];}
            \\for(uint v=b+sg*stride;v<n;v+=8*stride){
            \\    const uint u=v+4*stride;
            \\    uint4 a0=0,b0=0;
            \\    if(l<k) a0=W[v*k+l];
            \\    if(l+32<k) b0=W[v*k+l+32];
            \\    uint4 a1=0,b1=0;
            \\    if(u<n){
            \\        if(l<k) a1=W[u*k+l];
            \\        if(l+32<k) b1=W[u*k+l+32];
            \\    }
            \\    uint4 x0=~(a0^s0),y0=~(b0^s1);
            \\    uint4 x1=~(a1^s0),y1=~(b1^s1);
            \\    {
            \\        uint4 c=popcount(x0)+popcount(x0&h0);
            \\        if(l>=k)c=0;
            \\        if(l+32<k)c+=popcount(y0)+popcount(y0&h1);
            \\        float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*float(scales[v]);
            \\        if(score>best){best=score;id=v;}
            \\    }
            \\    if(u<n){
            \\        uint4 c=popcount(x1)+popcount(x1&h0);
            \\        if(l>=k)c=0;
            \\        if(l+32<k)c+=popcount(y1)+popcount(y1&h1);
            \\        float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*float(scales[u]);
            \\        if(score>best){best=score;id=u;}
            \\    }
            \\}
            \\if(l==0){peaks[sg]=best; winners[sg]=id;}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if(sg==0){
            \\    float val=peaks[l&3];
            \\    float peak=simd_max(val);
            \\    uint win=simd_min(val==peak?winners[l&3]:0xffffffffu);
            \\    if(l==0) ids[b]=win==0xffffffffu?b:win;
            \\}
            ,
        },
        .{
            .name = "sushi_m5_fast8_rerank",
            .inputs = &.{ input("x", .bfloat16), input("w", .int8), input("sc", .float16), input("ids", .uint32) },
            .outputs = &.{output("scores", .float32)},
            .params = &.{},
            .source =
            \\const uint i=threadgroup_position_in_grid.x*4+simdgroup_index_in_threadgroup;
            \\const uint l=thread_index_in_simdgroup, v=ids[i], d=w_shape[1];
            \\float acc=0.f;
            \\for(uint j=l*16;j<d;j+=512){
            \\    const device char4* p=(const device char4*)(w+v*d+j);
            \\    const device bfloat4* a=(const device bfloat4*)(x+j);
            \\    float z=0.f;
            \\    #pragma unroll
            \\    for(uint k=0;k<4;k++) z+=dot(float4(a[k]),float4(p[k]));
            \\    acc=fma(z,float(sc[(j/128)*uint(w_shape[0])+v]),acc);
            \\}
            \\float score=simd_sum(acc);
            \\if(l==0) scores[i]=score;
            ,
        },
        .{
            .name = "sushi_m5_draft_pick",
            .inputs = &.{ input("scores", .float32), input("ids", .uint32) },
            .outputs = &.{ output("token", .uint32), output("confidence", .float32) },
            .params = &.{.{ .name = "MAPPED", .kind = .fc_bool }},
            .source =
            \\const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, t=sg*32+l;
            \\const uint n=scores_shape[0];
            ++ "\n" ++ pickBody,
        },
    };

    pub const specs = scalar ++ [_]custom.KernelSpec{
        .{
            .name = "sushi_m5_coarse2_topk_batch",
            .inputs = scalar[1].inputs,
            .outputs = scalar[1].outputs,
            .params = &.{
                .{ .name = "CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
                .{ .name = "WIDTH", .kind = .ct_int, .ints = &.{ 44, 64 } },
                .{ .name = "ROWS", .kind = .fc_int },
            },
            .source =
            \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
            \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x, k=width/4;
            \\threadgroup uint4 signs[CAP][WIDTH], high[CAP][WIDTH];
            \\threadgroup float peaks[CAP][4];
            \\threadgroup uint winners[CAP][4];
            \\for (uint r=0;r<ROWS;r++){
            \\    float sum=0.f;
            \\    for(uint j=sg;j<width;j+=4) sum+=abs(float(x[(r*width+j)*32+l]));
            \\    sum=simd_sum(sum);
            \\    if(l==0) peaks[r][sg]=sum;
            \\}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\for(uint r=0;r<ROWS;r++){
            \\    float thr=(peaks[r][0]+peaks[r][1]+peaks[r][2]+peaks[r][3])*(0.7979f/float(32*width));
            \\    for(uint j=sg;j<width;j+=4){
            \\        float z=float(x[(r*width+j)*32+l]);
            \\        uint s=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
            \\        uint h=uint(static_cast<simd_vote::vote_t>(simd_ballot(abs(z)>=thr)));
            \\        if(l==0){
            \\            ((threadgroup uint*)signs[r])[j]=s;
            \\            ((threadgroup uint*)high[r])[j]=h;
            \\        }
            \\    }
            \\}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\int bias[CAP];
            \\float best[CAP];
            \\uint id[CAP];
            \\#pragma unroll
            \\for(uint r=0;r<CAP;r++) if(r<ROWS){
            \\    uint extra=0;
            \\    for(uint j=l;j<width;j+=32) extra+=popcount(((threadgroup uint*)high[r])[j]);
            \\    bias[r]=int(32*width+simd_sum(extra));
            \\    best[r]=-INFINITY;
            \\    id[r]=0xffffffffu;
            \\}
            \\const device uint4* W=(const device uint4*)codes;
            \\for(uint v=b+sg*stride;v<uint(codes_shape[0]);v+=4*stride){
            \\    uint totals[CAP]={};
            \\    for(uint j=l;j<k;j+=32){
            \\        uint4 a=W[v*k+j];
            \\        #pragma unroll
            \\        for(uint r=0;r<CAP;r++) if(r<ROWS){
            \\            uint4 z=~(a^signs[r][j]);
            \\            uint4 c=popcount(z)+popcount(z&high[r][j]);
            \\            totals[r]+=c.x+c.y+c.z+c.w;
            \\        }
            \\    }
            \\    float scale=float(scales[v]);
            \\    #pragma unroll
            \\    for(uint r=0;r<CAP;r++) if(r<ROWS){
            \\        float score=float(2*int(simd_sum(totals[r]))-bias[r])*scale;
            \\        if(score>best[r]){best[r]=score;id[r]=v;}
            \\    }
            \\}
            \\#pragma unroll
            \\for(uint r=0;r<CAP;r++) if(r<ROWS && l==0){peaks[r][sg]=best[r]; winners[r][sg]=id[r];}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if(sg==0) for(uint r=0;r<ROWS;r++){
            \\    float val=peaks[r][l&3];
            \\    float peak=simd_max(val);
            \\    uint win=simd_min(val==peak?winners[r][l&3]:0xffffffffu);
            \\    if(l==0) ids[r*stride+b]=win==0xffffffffu?b:win;
            \\}
            ,
        },
        .{
            .name = "sushi_m5_fast8_rerank_batch",
            .inputs = scalar[2].inputs,
            .outputs = scalar[2].outputs,
            .params = &.{},
            .source =
            \\const uint row=threadgroup_position_in_grid.y;
            \\x+=row*uint(w_shape[1]);
            \\ids+=row*uint(ids_shape[1]);
            \\scores+=row*uint(ids_shape[1]);
            ++ "\n" ++ scalar[2].source,
        },
        .{
            .name = "sushi_m5_draft_pick_batch",
            .inputs = scalar[3].inputs,
            .outputs = scalar[3].outputs,
            .params = scalar[3].params,
            .source =
            \\const uint row=threadgroup_position_in_grid.y;
            \\const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, t=sg*32+l;
            \\const uint n=scores_shape[1];
            \\scores+=row*n;
            \\if(MAPPED) ids+=row*n;
            \\token+=row;
            \\confidence+=row;
            ++ "\n" ++ pickBody,
        },
    };
};

pub const wide_res = struct {
    pub const write_source =
        \\const size_t i = size_t(thread_position_in_grid.x);
        \\const size_t d = size_t(D);
        \\const float mf = as_type<float>(MAX_FORGET);
        \\float w[3], r[3];
        \\#pragma clang loop unroll(full)
        \\for (uint s=0; s<3; ++s) {
        \\  w[s] = 2.f / (1.f + metal::precise::exp(-wr[s]));
        \\  r[s] = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[s])), 1.f);
        \\}
        \\if ((D & 3) == 0) {
        \\  const size_t d4 = d / 4;
        \\  const size_t base4 = (i / d4) * (3 * d4) + (i % d4);
        \\  float4 u = float4(reinterpret_cast<const device bfloat4*>(update)[i]);
        \\  if (EXTRA) u += float4(reinterpret_cast<const device bfloat4*>(extra)[i]);
        \\  device float4* s4 = reinterpret_cast<device float4*>(streams);
        \\  #pragma clang loop unroll(full)
        \\  for (uint s=0; s<3; ++s) {
        \\    size_t j = base4 + size_t(s)*d4;
        \\    s4[j] = fma(u, float4(w[s]), s4[j]*float4(r[s]));
        \\  }
        \\} else {
        \\  const size_t base = (i / d) * (3 * d) + (i % d);
        \\  float u = float(update[i]);
        \\  if (EXTRA) u += float(extra[i]);
        \\  for (uint s=0; s<3; ++s) {
        \\    size_t j = base + size_t(s)*d;
        \\    streams[j] = fma(u,w[s],streams[j]*r[s]);
        \\  }
        \\}
    ;

    // Both readers share the same FP32 stream loads and round each mixed activation to BF16 before RMSNorm.
    // Dual reads overlap both norm loads with the mix. The shape check bounds all
    // element offsets to 32 bits, keeping the extra live weights below the next register tier.
    pub const read_source =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const size_t row = size_t(threadgroup_position_in_grid.x);
        \\const size_t d = size_t(D);
        \\threadgroup float2 partial[16];
        \\float2 g[3];
        \\for (uint s=0; s<3; ++s) {
        \\  g[s].x = 1.f / (1.f + metal::precise::exp(-logits[s]));
        \\  g[s].y = DUAL ? (1.f / (1.f + metal::precise::exp(-logits2[s]))) : 0.f;
        \\}
        \\const uint threads = D>4096 ? 512 : 256;
        \\const size_t d4 = d / 4;
        \\bfloat4 mixed_x[4], mixed_y[4], wx[4], wy[4];
        \\bfloat2 mixed[16];
        \\float2 ss = float2(0.f);
        \\if ((D & 3) == 0) {
        \\  const device float4* s4 = reinterpret_cast<const device float4*>(streams);
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<4; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4) continue;
        \\    if (DUAL || ROTATE0) {
        \\      wx[j] = reinterpret_cast<const device bfloat4*>(weight)[i];
        \\      if (DUAL) wy[j] = reinterpret_cast<const device bfloat4*>(weight2)[i];
        \\    }
        \\    float4 mx = 0.f, my = 0.f;
        \\    #pragma clang loop unroll(full)
        \\    for (uint s=0; s<3; ++s) {
        \\      const size_t idx = (3*row+s)*d4+i;
        \\      float4 v = s4[uint(idx)];
        \\      mx = fma(float4(g[s].x),v,mx);
        \\      if (DUAL) my = fma(float4(g[s].y),v,my);
        \\    }
        \\    mixed_x[j] = bfloat4(mx);
        \\    float4 fx = float4(mixed_x[j]);
        \\    ss.x += dot(fx,fx);
        \\    if (DUAL) {
        \\      mixed_y[j] = bfloat4(my);
        \\      float4 fy = float4(mixed_y[j]);
        \\      ss.y += dot(fy,fy);
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= uint(D)) continue;
        \\    float2 m = float2(0.f);
        \\    for (uint s=0; s<3; ++s) m = fma(g[s],float2(streams[(3*row+s)*d+i]),m);
        \\    bfloat16_t bx = bfloat16_t(m.x);
        \\    bfloat16_t by = DUAL ? bfloat16_t(m.y) : bfloat16_t(0.f);
        \\    mixed[j] = bfloat2(bx,by);
        \\    float2 mf = float2(float(bx), float(by));
        \\    ss = fma(mf,mf,ss);
        \\  }
        \\}
        \\ss = simd_sum(ss);
        \\if (!lane) partial[sg] = ss;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\ss = simd_sum(lane < threads/32 ? partial[lane] : float2(0.f));
        \\float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\if ((D & 3) == 0) {
        \\  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<4; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4) continue;
        \\    float4 w = float4((DUAL || ROTATE0) ? wx[j] : reinterpret_cast<const device bfloat4*>(weight)[i]);
        \\    const size_t dst = row*d4+i;
        \\    bfloat4 x = bfloat4(float4(mixed_x[j])*inv.x*w);
        \\    out4[uint(dst)] = ROTATE0 ? rotate_bf16(x, i*4, lane) : x;
        \\    if (DUAL) {
        \\      float4 w2 = float4(wy[j]);
        \\      bfloat4 y = bfloat4(float4(mixed_y[j])*inv.y*w2);
        \\      out4[uint((row+size_t(streams_shape[0]))*d4+i)] = ROTATE1 ? rotate_bf16(y, i*4, lane) : y;
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= uint(D)) continue;
        \\    float2 y = float2(mixed[j]) * inv;
        \\    out[row*d+i] = bfloat16_t(y.x*float(weight[i]));
        \\    if (DUAL) out[(row+size_t(streams_shape[0]))*d+i] = bfloat16_t(y.y*float(weight2[i]));
        \\  }
        \\}
    ;

    pub const specs = [_]custom.KernelSpec{
        .{ .name = "sushi_mistral5_wide_write", .source = write_source, .inputs = &.{
            .{ .name = "update", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "extra", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "wr", .ty = .{ .fixed = .float32 } },      .{ .name = "ret", .ty = .{ .fixed = .float32 } },
        }, .outputs = &.{.{ .name = "streams", .ty = .{ .fixed = .float32 } }}, .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "MAX_FORGET", .kind = .fc_int, .default_int = @bitCast(@as(f32, 0.1)) },
            .{ .name = "EXTRA", .kind = .fc_bool },
        } },
        .{ .header = mlp.rotation_header, .name = "sushi_mistral5_wide_read", .source = read_source, .inputs = &.{
            .{ .name = "streams", .ty = .{ .fixed = .float32 } },  .{ .name = "logits", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },  .{ .name = "logits2", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight2", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }}, .params = &.{ .{ .name = "ROTATE0", .kind = .fc_bool }, .{ .name = "ROTATE1", .kind = .fc_bool }, .{ .name = "D", .kind = .fc_int }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "EPS2", .kind = .fc_int }, .{ .name = "DUAL", .kind = .fc_bool } } },
    };
};

pub const gdp = struct {
    pub const conv_source =
        \\const uint c = thread_position_in_grid.x * 4;
        \\const uint q_dim = uint(HEADS) * 128u;
        \\const uint qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(HEADS) * 704u;
        \\const uint k_dim = 3u * q_dim;
        \\const uint v_dim = uint(HEADS) * 192u;
        \\const device bfloat16_t* src = PACKED || c < q_dim ? q : (c < qk_dim ? k : v);
        \\const size_t src_stride = PACKED ? size_t(HEADS)*772u : c < q_dim ? q_dim : (c < qk_dim ? k_dim : v_dim);
        \\const size_t src_col = PACKED || c < q_dim ? c : (c < qk_dim ? c - q_dim : c - qk_dim);
        \\device float4* history = reinterpret_cast<device float4*>(hist);
        \\float4 p[3], w[4];
        \\for (uint r=0; r<3; ++r) p[r] = COLD ? float4(0.f) : history[(r*ch+c)/4];
        \\for (uint j=0; j<4; ++j) {
        \\  float4 taps = float4(reinterpret_cast<const device bfloat4*>(filter)[c+j]);
        \\  for (uint r=0; r<4; ++r) w[r][j] = taps[r];
        \\}
        \\for (int t=0; t<q_shape[0]; ++t) {
        \\  const size_t row_in = size_t(t)*src_stride + src_col;
        \\  float4 x = float4(*reinterpret_cast<const device bfloat4*>(src+row_in));
        \\  float4 y = fma(x,w[3],fma(p[2],w[2],fma(p[1],w[1],p[0]*w[0])));
        \\  p[0]=p[1]; p[1]=p[2]; p[2]=x;
        \\  y *= 1.f/(1.f+metal::precise::exp(-y));
        \\  if (c<qk_dim) {
        \\    float scale = c<q_dim ? 0.08838834764831845f : 1.f;
        \\    y *= scale * metal::precise::rsqrt(simd_sum(dot(y,y))+1.e-6f);
        \\  }
        \\  const size_t row_out = size_t(t)*ch + c;
        \\  *reinterpret_cast<device float4*>(z+row_out)=y;
        \\}
        \\for (uint r=0; r<3; ++r)
        \\  history[(r*ch+c)/4]=p[r];
    ;

    // One SIMD group per state row. Prefill keeps the row
    // in registers across the entire chunk, with no scratch for expanded GDN steps.
    pub const step_source =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint i = thread_position_in_grid.x / 32;
        \\const uint head = i/64;
        \\const uint h_cnt = uint(HEADS);
        \\const size_t q_dim = size_t(h_cnt) * 128u;
        \\const size_t qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(h_cnt) * 704u;
        \\const size_t out_dim = size_t(h_cnt) * 64u;
        \\device float4* state4 = reinterpret_cast<device float4*>(state);
        \\const device float4* z4 = reinterpret_cast<const device float4*>(z);
        \\float4 s = COLD ? float4(0.f) : state4[i*32+lane];
        \\const float rate = -metal::precise::exp(alog[head]);
        \\for (int t=0; t<z_shape[0]; ++t) {
        \\  const size_t base = size_t(t)*ch;
        \\  float x = float(decay[(PACKED ? size_t(t)*772u+768u : size_t(t))*h_cnt+head]) + bias[head];
        \\  float g = rate * (x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
        \\  if (BOUNDED) g = max(g,as_type<float>(LOWER));
        \\  s *= metal::precise::exp(g);
        \\  #pragma clang loop unroll(full)
        \\  for (uint h=0; h<3; ++h) {
        \\    uint u = head*3+h;
        \\    float4 key = z4[(base+q_dim)/4+32u*u+lane];
        \\    float v = z[base+qk_dim+size_t(64u*u)+(i%64)];
        \\    float b = 1.f/(1.f+metal::precise::exp(-float(beta[(PACKED ? size_t(t)*772u+769u : size_t(t)*3u)*h_cnt+u])));
        \\    float delta = (v-simd_sum(dot(s,key)))*b;
        \\    s = fma(key,float4(delta),s);
        \\  }
        \\  float4 q = z4[base/4+32u*head+lane];
        \\  float y = simd_sum(dot(s,q));
        \\  if (!lane) result[size_t(t)*out_dim+i]=y;
        \\}
        \\state4[i*32+lane]=s;
    ;

    pub const gate_source =
        \\const size_t c = thread_position_in_grid.x;
        \\const size_t row = thread_position_in_grid.y;
        \\const size_t i = row*size_t(HEADS)*32u+c;
        \\const size_t off = PACKED ? (row*386u+352u)*size_t(HEADS)+c : i;
        \\float2 g = float2(reinterpret_cast<const device bfloat2*>(wo_gate)[off]);
        \\g *= 1.f/(1.f+metal::precise::exp(-g));
        \\float2 y = reinterpret_cast<const device float2*>(result)[i];
        \\if (!BEFORE) y *= g;
        \\y *= metal::precise::rsqrt(simd_sum(dot(y,y))/64.f + as_type<float>(EPS));
        \\y *= float2(reinterpret_cast<const device bfloat2*>(weight)[c]);
        \\if (BEFORE) y *= g;
        \\reinterpret_cast<device bfloat2*>(out)[i]=bfloat2(y);
    ;

    pub const specs = [_]custom.KernelSpec{
        .{ .name = "sushi_mistral5_gdp_conv", .source = conv_source, .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "k", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "filter", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &.{ .{ .name = "hist", .ty = .{ .fixed = .float32 } }, .{ .name = "z", .ty = .{ .fixed = .float32 } } }, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "PACKED", .kind = .fc_bool } } },
        .{ .name = "sushi_mistral5_gdp_step", .source = step_source, .inputs = &.{
            .{ .name = "z", .ty = .{ .fixed = .float32 } },    .{ .name = "decay", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "beta", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "alog", .ty = .{ .fixed = .float32 } }, .{ .name = "bias", .ty = .{ .fixed = .float32 } },
        }, .outputs = &.{ .{ .name = "state", .ty = .{ .fixed = .float32 } }, .{ .name = "result", .ty = .{ .fixed = .float32 } } }, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "BOUNDED", .kind = .fc_bool }, .{ .name = "LOWER", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } } },
        .{ .name = "sushi_mistral5_gdp_gate", .source = gate_source, .inputs = &.{
            .{ .name = "result", .ty = .{ .fixed = .float32 } },  .{ .name = "wo_gate", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }}, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "BEFORE", .kind = .fc_bool }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } } },
        // Eight SIMD groups share one head's normalized Q, three K and three V vectors.
        // Only the first tile writes the next history. All tiles read the same old rows.
        .{
            .name = "sushi_m5_gdp_step1",
            .inputs = &.{ input("packed_in", .bfloat16), input("filter", .bfloat16), input("hist", .float32), input("alog", .float32), input("bias", .float32) },
            .outputs = &.{ output("state", .float32), output("result", .float32), output("next_hist", .float32) },
            .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "BOUNDED", .kind = .fc_bool }, .{ .name = "LOWER", .kind = .fc_int } },
            .source =
            \\const uint tid = thread_position_in_threadgroup.x;
            \\const uint lane = tid%32, sg = tid/32;
            \\const uint tg = threadgroup_position_in_grid.x;
            \\const uint head = tg/8, row = (tg%8)*8+sg;
            \\const uint H = uint(HEADS), stride = H*176;
            \\threadgroup float4 vec[176];
            \\if (tid < 176) {
            \\  uint c = tid<32 ? head*32+tid : tid<128 ? H*32+head*96+tid-32 : H*128+head*48+tid-128;
            \\  const device float4* old = reinterpret_cast<const device float4*>(hist);
            \\  float4 a = COLD ? float4(0) : old[c];
            \\  float4 b = COLD ? float4(0) : old[c+stride];
            \\  float4 d = COLD ? float4(0) : old[c+2*stride];
            \\  float4 x = float4(reinterpret_cast<const device bfloat4*>(packed_in)[c]);
            \\  if (tg%8==0) {
            \\    device float4* dst = reinterpret_cast<device float4*>(next_hist);
            \\    dst[c]=b; dst[c+stride]=d; dst[c+2*stride]=x;
            \\  }
            \\  float4 w[4];
            \\  for (uint j=0;j<4;++j) {
            \\    float4 taps = float4(reinterpret_cast<const device bfloat4*>(filter)[4*c+j]);
            \\    for (uint r=0;r<4;++r) w[r][j]=taps[r];
            \\  }
            \\  float4 y = fma(x,w[3],fma(d,w[2],fma(b,w[1],a*w[0])));
            \\  y *= 1.f/(1.f+metal::precise::exp(-y));
            \\  if (tid<128) y *= (tid<32 ? 0.08838834764831845f : 1.f)*metal::precise::rsqrt(simd_sum(dot(y,y))+1.e-6f);
            \\  vec[tid]=y;
            \\}
            \\const uint i = head*64+row;
            \\device float4* state4 = reinterpret_cast<device float4*>(state);
            \\float4 s = COLD ? float4(0.f) : state4[i*32+lane];
            \\float x = float(packed_in[768*H+head])+bias[head];
            \\float g = -metal::precise::exp(alog[head])*(x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
            \\if (BOUNDED) g = max(g,as_type<float>(LOWER));
            \\s *= metal::precise::exp(g);
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\#pragma clang loop unroll(full)
            \\for (uint h=0;h<3;++h) {
            \\  float4 key = vec[32*(h+1)+lane];
            \\  float v = vec[128+16*h+row/4][row%4];
            \\  float b = 1.f/(1.f+metal::precise::exp(-float(packed_in[769*H+3*head+h])));
            \\  float delta = (v-simd_sum(dot(s,key)))*b;
            \\  s = fma(key,float4(delta),s);
            \\}
            \\state4[i*32+lane]=s;
            \\float y = simd_sum(dot(s,vec[lane]));
            \\if (!lane) result[i]=y;
            ,
        },
    };
};

pub const gdp_prefill = struct {
    const step = gdp.specs[1];
    pub const specs = [_]custom.KernelSpec{.{
        .name = "sushi_mistral5_gdp_step_prefill",
        .inputs = step.inputs,
        .outputs = step.outputs,
        .params = step.params,
        .source =
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint tg = threadgroup_position_in_grid.x;
        \\const uint head = tg / 4, dv_row = (tg % 4) * 16 + tid / 32;
        \\const uint lane = tid % 32, i = head * 64 + dv_row;
        \\const size_t q_dim = size_t(HEADS) * 128, qk_dim = 4 * q_dim;
        \\const size_t ch = size_t(HEADS) * 704, out_dim = size_t(HEADS) * 64;
        \\const size_t h_cnt = size_t(HEADS);
        \\const uint T = uint(z_shape[0]);
        \\threadgroup float4 q_s[8][32];
        \\threadgroup float4 k_s[8][3][32];
        \\threadgroup float dec_s[8], beta_s[8][3];
        \\float4 s;
        \\for (uint j=0; j<4; ++j) s[j] = COLD ? 0.f : state[size_t(i)*128+lane*4+j];
        \\const float rate = -metal::precise::exp(alog[head]);
        \\for (uint t0=0; t0<T; t0+=8) {
        \\  const uint tb = min(8u, T-t0);
        \\  // Each SIMD group copies one contiguous Q or K vector per pass.
        \\  for (uint slot=tid; slot<tb*128; slot+=512) {
        \\    const uint dt = slot/128, plane = (slot/32)%4;
        \\    const size_t base = size_t(t0+dt)*ch;
        \\    const size_t offset = plane == 0 ? head*128 : q_dim + (head*3+plane-1)*128;
        \\    const float4 vec = *reinterpret_cast<const device float4*>(z+base+offset+lane*4);
        \\    if (plane == 0) q_s[dt][lane] = vec;
        \\    else k_s[dt][plane-1][lane] = vec;
        \\  }
        \\  if (tid < tb) {
        \\    const size_t row_t = size_t(t0+tid);
        \\    float x = float(decay[(PACKED ? row_t*772u+768u : row_t)*h_cnt+head]) + bias[head];
        \\    float g = rate * (x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
        \\    if (BOUNDED) g = max(g,as_type<float>(LOWER));
        \\    dec_s[tid] = metal::precise::exp(g);
        \\    for (uint h=0; h<3; ++h)
        \\      beta_s[tid][h] = 1.f/(1.f+metal::precise::exp(-float(beta[(PACKED ? row_t*772u+769u : row_t*3u)*h_cnt+head*3+h])));
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint dt=0; dt<tb; ++dt) {
        \\    s *= dec_s[dt];
        \\    #pragma clang loop unroll(full)
        \\    for (uint h=0; h<3; ++h) {
        \\      float4 key = k_s[dt][h][lane];
        \\      float v = z[size_t(t0+dt)*ch+qk_dim+(head*3+h)*64+dv_row];
        \\      float delta = (v-simd_sum(dot(s,key)))*beta_s[dt][h];
        \\      s = fma(key,float4(delta),s);
        \\    }
        \\    float y = simd_sum(dot(s,q_s[dt][lane]));
        \\    if (!lane) result[size_t(t0+dt)*out_dim+i] = y;
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\for (uint j=0; j<4; ++j) state[size_t(i)*128+lane*4+j] = s[j];
        ,
    }};
};

pub const gdp_trace = struct {
    // The final outer block in both base kernels is the token loop. Save the initial
    // registers before it and each completed prefix inside it.
    fn traced(comptime base: custom.KernelSpec, comptime name: []const u8, comptime initial: []const u8, comptime store: []const u8) custom.KernelSpec {
        @setEvalBranchQuota(20000);
        const start = std.mem.indexOf(u8, base.source, "for (int t=0;") orelse @compileError("missing GDP token loop");
        const end = std.mem.lastIndexOf(u8, base.source, "\n}") orelse @compileError("missing GDP token loop");
        var spec = base;
        spec.name = base.name ++ "_trace";
        spec.source = base.source[0..start] ++ initial ++ "\n" ++ base.source[start..end] ++ "\n" ++ store ++ base.source[end..];
        spec.outputs = base.outputs ++ &[_]custom.OutputSlot{output(name, .float32)};
        return spec;
    }

    // Trace buffers are fresh and both channel strides and thread offsets are float4-aligned.
    pub const specs = [_]custom.KernelSpec{
        traced(gdp.specs[0], "hist_seq",
            \\for (uint r=0; r<3; ++r)
            \\  *reinterpret_cast<device float4*>(hist_seq+r*ch+c)=p[r];
        ,
            \\  for (uint r=0; r<3; ++r)
            \\    *reinterpret_cast<device float4*>(hist_seq+(size_t(t + 1)*3+r)*ch+c)=p[r];
        ),
        traced(gdp.specs[1], "state_seq",
            \\*reinterpret_cast<device float4*>(state_seq+i*128+lane*4)=s;
        ,
            \\  *reinterpret_cast<device float4*>(state_seq+(size_t(t + 1)*out_dim+i)*128+lane*4)=s;
        ),
    };
};

pub const idx = struct {
    pub const fp8_header =
        \\inline float m5_scale(float peak) {
        \\    return as_type<float>((as_type<uint>(peak / 448.0f) + 0x7fffffu) & 0x7f800000u);
        \\}
        \\inline uchar m5_encode(float x) {
        \\    uint b = as_type<uint>(x);
        \\    const uint sign = (b >> 24) & 128u;
        \\    b &= 0x7fffffffu;
        \\    if (b > 0x7f800000u) return uchar(sign | 127u);
        \\    if (b < (121u << 23)) return uchar(sign | uint(rint(abs(x)*512.0f)));
        \\    uint code = ((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u;
        \\    return uchar(sign | min(code,126u));
        \\}
        \\inline float m5_decode(uchar x) {
        \\    uint m = uint(x & 127);
        \\    if (m == 127u) return NAN;
        \\    float v = m < 8 ? float(m) / 512.0f : as_type<float>((m + 960u) << 20);
        \\    return (x & 128) ? -v : v;
        \\}
        \\inline float4 m5_decode(uchar4 x) {
        \\    // E4M3 fits binary16 with a bias difference of eight, including subnormals.
        \\    ushort4 m=ushort4(x)&ushort(127);
        \\    ushort4 bits=(m<<7)|((ushort4(x)&ushort(128))<<8);
        \\    return select(float4(as_type<half4>(bits))*256.f,float4(NAN),m==ushort(127));
        \\}
    ;
    pub const norm_source =
        \\uint tid=thread_position_in_threadgroup.x, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint n=x_shape[1];
        \\size_t base=size_t(threadgroup_position_in_grid.y)*n;
        \\if((n&3) || n>8192) {
        \\    if(sg) return;
        \\    float sum=0, sq=0;
        \\    for(uint i=lane;i<n;i+=32) sum+=float(x[base+i]);
        \\    float mean=simd_sum(sum)/float(n);
        \\    for(uint i=lane;i<n;i+=32) {
        \\        float v=float(x[base+i])-mean;
        \\        sq+=v*v;
        \\    }
        \\    float inv=precise::rsqrt(simd_sum(sq)/float(n)+as_type<float>(EPS));
        \\    for(uint i=lane;i<n;i+=32)
        \\        out[base+i]=bfloat16_t((float(x[base+i])-mean)*inv*float(w[i])+float(bias[i]));
        \\    return;
        \\}
        \\threadgroup float red[8];
        \\float4 buf[8], sum=0, sq=0;
        \\#pragma clang loop unroll(full)
        \\for(uint k=0;k<8;k++) {
        \\    uint i=tid+256*k;
        \\    if(i<n/4) {
        \\        buf[k]=float4(reinterpret_cast<const device bfloat4*>(x+base)[i]);
        \\        sum+=buf[k];
        \\    }
        \\}
        \\float partial=simd_sum((sum.x+sum.y)+(sum.z+sum.w));
        \\if(!lane) red[sg]=partial;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float mean=simd_sum(lane<8?red[lane]:0.f)/float(n);
        \\#pragma clang loop unroll(full)
        \\for(uint k=0;k<8;k++) if(tid+256*k<n/4) {
        \\    buf[k]-=mean;
        \\    sq=fma(buf[k],buf[k],sq);
        \\}
        \\partial=simd_sum((sq.x+sq.y)+(sq.z+sq.w));
        \\// All groups must finish reading the mean before reusing red.
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(!lane) red[sg]=partial;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float inv=precise::rsqrt(simd_sum(lane<8?red[lane]:0.f)/float(n)+as_type<float>(EPS));
        \\#pragma clang loop unroll(full)
        \\for(uint k=0;k<8;k++) {
        \\    uint i=tid+256*k;
        \\    if(i<n/4) {
        \\        float4 scale=float4(reinterpret_cast<const device bfloat4*>(w)[i]);
        \\        float4 shift=float4(reinterpret_cast<const device bfloat4*>(bias)[i]);
        \\        reinterpret_cast<device bfloat4*>(out+base)[i]=bfloat4(buf[k]*inv*scale+shift);
        \\    }
        \\}
    ;
    pub const quant_source =
        \\uint lane = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.y;
        \\device uchar* dst = out + size_t(start[0]+h)*132;
        \\float a[4], peak = 1e-10f;
        \\for(uint i=0;i<4;i++) {
        \\    a[i]=float(x[size_t(h)*128+lane+i*32]);
        \\    peak=max(peak,abs(a[i]));
        \\}
        \\float scale=m5_scale(simd_max(peak));
        \\if(lane==0) reinterpret_cast<device float*>(dst+128)[0]=scale;
        \\for(uint i=0;i<4;i++) dst[lane+i*32]=m5_encode(a[i]/scale);
    ;
    pub const score_source =
        \\uint lane=thread_index_in_simdgroup, j=4*threadgroup_position_in_grid.x;
        \\uint t=threadgroup_position_in_grid.y, heads=uint(N_HEADS);
        \\uint n=uint(start[0])+uint(q_shape[0])/heads;
        \\uint visible=uint(start[0])+t+1;
        \\float4 score=0;
        \\if(j<visible) {
        \\    float4 key[4], ks;
        \\    #pragma unroll
        \\    for(uint i=0;i<4;i++) {
        \\        const device uchar* p=keys+size_t(min(j+i,visible-1))*132;
        \\        key[i]=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
        \\        ks[i]=*reinterpret_cast<const device float*>(p+128);
        \\    }
        \\    for(uint h=0;h<heads;h++) {
        \\        size_t id=size_t(t)*heads+h;
        \\        const device uchar* p=q+id*132;
        \\        float4 query=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
        \\        float weight=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
        \\        float4 dots;
        \\        #pragma unroll
        \\        for(uint i=0;i<4;i++) dots[i]=dot(query,key[i]);
        \\        score+=weight*max(simd_sum(dots),0.f);
        \\    }
        \\    score*=ks;
        \\}
        \\if(lane<4 && j+lane<n) scores[size_t(t)*n+j+lane]=j+lane<visible?score[lane]:-INFINITY;
    ;
    pub const score_mma_source =
        \\uint tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup;
        \\uint s0=threadgroup_position_in_grid.x*32, t0=threadgroup_position_in_grid.y*16;
        \\uint heads=uint(N_HEADS), rows=uint(q_shape[0])/heads, p0=uint(start[0]);
        \\uint end_key=p0+rows, n=max(end_key,2048u);
        \\uint c=tid%32, j=s0+c;
        \\if(s0>=p0+min(t0+16u,rows)) {
        \\    for(uint t=t0+tid/32;t<min(t0+16u,rows);t+=4)
        \\        if(j<n) scores[size_t(t)*n+j]=-INFINITY;
        \\    return;
        \\}
        \\threadgroup half K_s[32][136], Q_s[16][136];
        \\threadgroup float ks_s[32], qw_s[16];
        \\for(uint i=tid/32;i<32;i+=4) {
        \\    const device uchar* p=keys+size_t(min(s0+i,end_key-1))*132;
        \\    half4 v=half4(m5_decode(reinterpret_cast<const device uchar4*>(p)[c]));
        \\    *reinterpret_cast<threadgroup half4*>(&K_s[i][4*c])=v;
        \\    if(c==0) ks_s[i]=*reinterpret_cast<const device float*>(p+128);
        \\}
        \\uint r0=(sg>>1)*8, c0=(sg&1)*16;
        \\// Each SIMD matrix lane owns two neighboring columns in each fragment.
        \\uint row=r0+((c>>2)&4)+((c>>1)&3), col=c0+((c>>1)&4)+2*(c&1);
        \\float2 left=0.f, right=0.f;
        \\for(uint h=0;h<heads;h++) {
        \\    for(uint r=tid/32;r<16;r+=4) {
        \\        size_t id=size_t(min(t0+r,rows-1))*heads+h;
        \\        const device uchar* p=q+id*132;
        \\        half4 v=half4(m5_decode(reinterpret_cast<const device uchar4*>(p)[c]));
        \\        *reinterpret_cast<threadgroup half4*>(&Q_s[r][4*c])=v;
        \\        if(c==0) qw_s[r]=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    simdgroup_float8x8 a=make_filled_simdgroup_matrix<float,8,8>(0.f), b=a;
        \\    for(uint k=0;k<128;k+=8) {
        \\        simdgroup_half8x8 x,y,z;
        \\        simdgroup_load(x,&Q_s[r0][k],136);
        \\        simdgroup_load(y,&K_s[c0][k],136,ulong2(0),true);
        \\        simdgroup_multiply_accumulate(a,x,y,a);
        \\        simdgroup_load(z,&K_s[c0+8][k],136,ulong2(0),true);
        \\        simdgroup_multiply_accumulate(b,x,z,b);
        \\    }
        \\    float w=qw_s[row];
        \\    for(uint u=0;u<2;u++) {
        \\        left[u]+=w*max(a.thread_elements()[u],0.f);
        \\        right[u]+=w*max(b.thread_elements()[u],0.f);
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\uint t=t0+row;
        \\for(uint u=0;u<2;u++) {
        \\    uint x=col+u;
        \\    if(t<rows && s0+x<n) scores[size_t(t)*n+s0+x]=s0+x<=p0+t ? left[u]*ks_s[x] : -INFINITY;
        \\    x+=8;
        \\    if(t<rows && s0+x<n) scores[size_t(t)*n+s0+x]=s0+x<=p0+t ? right[u]*ks_s[x] : -INFINITY;
        \\}
    ;
    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_layer_norm", .source = norm_source, .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16), input("bias", .bfloat16) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "EPS", .kind = .fc_int, .default_int = @bitCast(@as(f32, 1e-6)) }} },
        .{ .name = "sushi_m5_quant", .source = quant_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("start", .int32) }, .outputs = &.{output("out", .uint8)} },
        .{ .name = "sushi_m5_score", .source = score_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_score_mma", .source = score_mma_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    };
};

pub const attn = struct {
    pub const store_source =
        \\uint g=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\uint lane=thread_position_in_threadgroup.x;
        \\const device bfloat16_t* src=(g<2?k:v)+size_t(t)*256+(g%2)*128;
        \\if (FP8) {
        \\    device uchar* row=cache+size_t(start[0]+t)*528;
        \\    float a[4], peak=0;
        \\    for(uint i=0;i<4;i++) {
        \\        a[i]=float(src[lane+32*i]);
        \\        peak=max(peak,abs(a[i]));
        \\    }
        \\    float scale=m5_scale(simd_max(peak));
        \\    if(lane==0) reinterpret_cast<device float*>(row+512)[g]=scale;
        \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=scale==0 ? 0 : m5_encode(a[i]/scale);
        \\} else {
        \\    device bfloat16_t* row=reinterpret_cast<device bfloat16_t*>(cache+size_t(start[0]+t)*1024);
        \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=src[lane+32*i];
        \\}
    ;

    const online_source =
        \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
        \\uint chunk=(n+7u)/8u, lo=sp*chunk, hi=stride==8 ? n : min(n,lo+chunk);
        \\size_t base=size_t(t)*size_t(N_HEADS)*256u+size_t(h)*256u;
        \\float query[8], acc[8]={};
        \\#pragma clang loop unroll(full)
        \\for(uint i=0;i<8;i++) query[i]=float(q[base+lane+32*i]);
        \\float m=-INFINITY,z=0;
        \\for(uint p=lo+sg;p<hi;p+=stride) {
        \\    uint j=visible<=2048 ? p : uint(ids[size_t(t)*2048u+p]);
        \\    if(j>=visible) continue;
        \\    float dotp=0;
        \\    if (FP8) {
        \\        const device uchar* row=cache+size_t(j)*528+lane;
        \\        const device float* scales=reinterpret_cast<const device float*>(cache+size_t(j)*528+512);
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<8;i++) dotp+=query[i]*(m5_decode(row[32*i])*scales[i/4]);
        \\        float s=simd_sum(dotp)*0.0625f;
        \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*(m5_decode(row[256+32*i])*scales[2+i/4]);
        \\        z=z*a+b;
        \\        m=next;
        \\    } else {
        \\        const device bfloat16_t* row=reinterpret_cast<const device bfloat16_t*>(cache+size_t(j)*1024)+lane;
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<8;i++) dotp+=query[i]*float(row[32*i]);
        \\        float s=simd_sum(dotp)*0.0625f;
        \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*float(row[256+32*i]);
        \\        z=z*a+b;
        \\        m=next;
        \\    }
        \\}
    ;

    pub const attention_source =
        \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\const uint stride=8, sp=0;
    ++ "\n" ++ online_source ++ "\n" ++
        \\threadgroup float part[8][128];
        \\if(lane==0) { part[0][sg]=m; part[0][8+sg]=z; }
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float peak=-INFINITY;
        \\for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
        \\float total=0, w[8];
        \\for(uint i=0;i<8;i++) {
        \\    float s=part[0][8+i];
        \\    float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
        \\    w[i]=factor;
        \\    total+=factor*s;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[i];
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(tid<128) {
        \\    float value=0;
        \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
        \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[4+i];
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(tid>=128) {
        \\    float value=0;
        \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
        \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
        \\}
    ;

    const split_merge =
        \\size_t slot=(size_t(t)*N_HEADS+h)*8+sp;
        \\if(lane==0) { tmp[0][sg]=m; tmp[0][4+sg]=z; }
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float peak=-INFINITY, total=0, w[4];
        \\for(uint i=0;i<4;i++) peak=max(peak,tmp[0][i]);
        \\for(uint i=0;i<4;i++) {
        \\    float mass=tmp[0][4+i];
        \\    w[i]=mass>0 ? precise::exp(tmp[0][i]-peak) : 0.f;
        \\    total+=w[i]*mass;
        \\}
        \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
        \\#pragma clang loop unroll(full)
        \\for(uint block=0;block<2;block++) {
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for(uint i=0;i<4;i++) tmp[sg][lane+32*i]=acc[4*block+i];
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    float value=0;
        \\    for(uint i=0;i<4;i++) value+=w[i]*tmp[i][tid];
        \\    part_out[slot*256+block*128+tid]=value;
        \\}
    ;

    const split_single =
        \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\uint h=tg/8, sp=tg%8;
        \\const uint stride=4;
    ++ "\n" ++ online_source ++ "\n" ++ split_merge;

    // Four SIMD groups keep the same strided softmax partitions for each head.
    const split_body =
        \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        \\uint h0=tg/8*heads, sp=tg%8;
        \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
        \\uint chunk=(n+7u)/8u, lo=sp*chunk, hi=min(n,lo+chunk);
        \\size_t base=(size_t(t)*N_HEADS+h0)*256;
        \\float query[heads][8], values[heads][8]={}, peaks[heads], masses[heads]={};
        \\for(uint r=0;r<heads;r++) {
        \\    for(uint i=0;i<8;i++) query[r][i]=float(q[base+r*256+lane+32*i]);
        \\    peaks[r]=-INFINITY;
        \\}
        \\// Each lane fetches one sparse ID for the next 32 iterations.
        \\uint pick=0;
        \\for(uint p=lo+sg;p<hi;p+=4) {
        \\    uint offset=((p-lo)/4)%32;
        \\    if(!offset && visible>2048 && p+lane*4<hi) pick=uint(ids[size_t(t)*2048u+p+lane*4]);
        \\    uint j=visible<=2048 ? p : simd_broadcast(pick,offset);
        \\    if(j>=visible) continue;
        \\    float kv[16];
        \\    const device uchar* row=cache+size_t(j)*528;
        \\    const device float* scales=reinterpret_cast<const device float*>(row+512);
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<16;i++) kv[i]=m5_decode(row[32*i+lane])*scales[i/4];
        \\    #pragma clang loop unroll(full)
        \\    for(uint r=0;r<heads;r++) {
        \\        float dotp=0;
        \\        for(uint i=0;i<8;i++) dotp+=query[r][i]*kv[i];
        \\        float s=simd_sum(dotp)*0.0625f, next=max(s,peaks[r]);
        \\        float a=masses[r]>0 ? precise::exp(peaks[r]-next) : 0.f, b=precise::exp(s-next);
        \\        for(uint i=0;i<8;i++) values[r][i]=a*values[r][i]+b*kv[8+i];
        \\        masses[r]=masses[r]*a+b;
        \\        peaks[r]=next;
        \\    }
        \\}
        \\#pragma clang loop unroll(full)
        \\for(uint r=0;r<heads;r++) {
        \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    uint h=h0+r;
        \\    float m=peaks[r], z=masses[r];
        \\    const thread float* acc=values[r];
    ++ "\n" ++ split_merge ++ "\n" ++
        \\}
    ;

    const split_source =
        \\threadgroup float tmp[4][128];
        \\if(!FP8) {
    ++ "\n" ++ split_single ++ "\n" ++
        \\} else if(threadgroups_per_grid.x==N_HEADS*8u) {
        \\constexpr uint heads=1;
    ++ "\n" ++ split_body ++ "\n" ++
        \\} else if(threadgroups_per_grid.x==N_HEADS*4u) {
        \\constexpr uint heads=2;
    ++ "\n" ++ split_body ++ "\n" ++
        \\} else {
        \\constexpr uint heads=4;
    ++ "\n" ++ split_body ++ "\n" ++
        \\}
    ;

    const reduce_source =
        \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\uint d=thread_position_in_threadgroup.x;
        \\size_t row=size_t(t)*N_HEADS+h;
        \\float peak=-INFINITY, total=0, val=0;
        \\for(uint i=0;i<8;i++) peak=max(peak,part_ml[row*16+i*2]);
        \\for(uint i=0;i<8;i++) {
        \\    size_t slot=row*8+i;
        \\    float z=part_ml[slot*2+1];
        \\    float w=z>0 ? precise::exp(part_ml[slot*2]-peak) : 0.f;
        \\    total+=w*z;
        \\    val+=w*part_out[slot*256+d];
        \\}
        \\out[row*256+d]=bfloat16_t(total>0 ? val/total : 0.f);
    ;

    const mma_header = idx.fp8_header ++ "\n" ++
        \\inline float4 m5_kv4(const device uchar* cache,uint row,uint d,bool fp8) {
        \\    if(fp8) {
        \\        const device uchar* p=cache+size_t(row)*528;
        \\        const device float* scales=reinterpret_cast<const device float*>(p+512);
        \\        return m5_decode(*reinterpret_cast<const device uchar4*>(p+d))*scales[d/128];
        \\    }
        \\    return float4(reinterpret_cast<const device bfloat4*>(cache+size_t(row)*1024)[d/4]);
        \\}
    ;

    pub const mma_source =
        \\uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
        \\uint tid=thread_position_in_threadgroup.x, sg=tid/32, lane=tid%32;
        \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
        \\size_t base=(size_t(t)*N_HEADS+h0)*256;
        \\uint r_sg=(sg>>2)*8, k_half=(sg>>1)&1, c_sg=(sg&1)*8;
        \\threadgroup float B_s[16][65], S_s[2][16][17];
        \\threadgroup float m_s[16], z_s[16], alpha_s[16];
        \\threadgroup uint idx_s[16];
        \\threadgroup uchar val_s[16];
        \\
        \\// Each lane owns two adjacent columns of one row in each 8x8 fragment.
        \\uint h_lane=r_sg+((lane>>2)&4)+((lane>>1)&3);
        \\uint col_lane=(sg&3)*64+((lane>>1)&4)+2*(lane&1);
        \\uint b_row=tid/16, dk=(tid%16)*4;
        \\// Q is invariant across sparse tiles. Keep the lane's BF16 pairs in registers.
        \\bfloat2 query[16];
        \\#pragma clang loop unroll(full)
        \\for(uint i=0;i<16;i++) {
        \\    uint d=(i/4)*64+k_half*32+(i%4)*8+col_lane%8;
        \\    query[i]=*reinterpret_cast<const device bfloat2*>(q+base+h_lane*256+d);
        \\}
        \\simdgroup_float8x8 o_acc[8];
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<8;j++) o_acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        \\if(tid<16) { m_s[tid]=-INFINITY; z_s[tid]=0.f; }
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint b0=0;b0<n;b0+=16) {
        \\    if(tid<16) {
        \\        uint p=b0+tid;
        \\        bool ok=p<n;
        \\        uint j=ok ? (visible<=2048u ? p : uint(ids[size_t(t)*2048u+p])) : 0u;
        \\        idx_s[tid]=j;
        \\        val_s[tid]=ok && j<visible;
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    // Two SIMD groups per key tile split each 64-wide dot product in half.
        \\    simdgroup_float8x8 s_acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        \\    #pragma clang loop unroll(full)
        \\    for(uint k0=0;k0<256;k0+=64) {
        \\        float4 k=val_s[b_row] ? m5_kv4(cache,idx_s[b_row],k0+dk,FP8) : float4(0);
        \\        for(uint u=0;u<4;u++) B_s[b_row][dk+u]=k[u];
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<4;i++) {
        \\            simdgroup_float8x8 qa,kb;
        \\            for(uint u=0;u<2;u++) qa.thread_elements()[u]=float(query[k0/16+i][u]);
        \\            simdgroup_load(kb,&B_s[c_sg][k_half*32+i*8],65,ulong2(0,0),true);
        \\            simdgroup_multiply_accumulate(s_acc,qa,kb,s_acc);
        \\        }
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }
        \\    simdgroup_store(s_acc,&S_s[k_half][r_sg][c_sg],17);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    if(tid<16) {
        \\        uint h=tid;
        \\        float peak=-INFINITY;
        \\        for(uint b=0;b<16;b++) {
        \\            float s=val_s[b] ? (S_s[0][h][b]+S_s[1][h][b])*0.0625f : -INFINITY;
        \\            S_s[0][h][b]=s;
        \\            peak=max(peak,s);
        \\        }
        \\        float next=max(m_s[h],peak);
        \\        float a=z_s[h]>0.f ? precise::exp(m_s[h]-next) : 0.f;
        \\        float sum_p=0.f;
        \\        for(uint b=0;b<16;b++) {
        \\            float p=val_s[b] && next>-INFINITY ? precise::exp(S_s[0][h][b]-next) : 0.f;
        \\            S_s[0][h][b]=p;
        \\            sum_p+=p;
        \\        }
        \\        alpha_s[h]=a;
        \\        z_s[h]=z_s[h]*a+sum_p;
        \\        m_s[h]=next;
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    float alpha=alpha_s[h_lane];
        \\    simdgroup_float8x8 pa0,pa1;
        \\    simdgroup_load(pa0,&S_s[0][r_sg][0],17);
        \\    simdgroup_load(pa1,&S_s[0][r_sg][8],17);
        \\
        \\    // Stage 16 columns from each 64-column band so all groups work on every slice.
        \\    #pragma clang loop unroll(full)
        \\    for(uint slice=0;slice<4;slice++) {
        \\        uint d=256+(dk/16)*64+slice*16+dk%16;
        \\        float4 v=val_s[b_row] ? m5_kv4(cache,idx_s[b_row],d,FP8) : float4(0);
        \\        for(uint u=0;u<4;u++) B_s[b_row][dk+u]=v[u];
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<2;j++) {
        \\            uint col=(sg&3)*16+j*8, tile=slice*2+j;
        \\            simdgroup_float8x8 vb;
        \\            o_acc[tile].thread_elements()[0]*=alpha;
        \\            o_acc[tile].thread_elements()[1]*=alpha;
        \\            simdgroup_load(vb,&B_s[0][col],65);
        \\            simdgroup_multiply_accumulate(o_acc[tile],pa0,vb,o_acc[tile]);
        \\            simdgroup_load(vb,&B_s[8][col],65);
        \\            simdgroup_multiply_accumulate(o_acc[tile],pa1,vb,o_acc[tile]);
        \\        }
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }
        \\}
        \\float z=z_s[h_lane];
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<8;j++) {
        \\    for(uint u=0;u<2;u++)
        \\        out[base+h_lane*256+col_lane+j*8+u]=bfloat16_t(z>0.f ? o_acc[j].thread_elements()[u]/z : 0.f);
        \\}
    ;

    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_kv_write", .source = store_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
        .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_mma", .source = mma_source, .header = mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_split", .source = split_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_reduce", .source = reduce_source, .inputs = &.{ input("part_out", .float32), input("part_ml", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "N_HEADS", .kind = .fc_int }} },
    };
};

pub const moe = struct {
    pub const gate_source =
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint e=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y*4;
        \\uint n=min(4u,uint(shortcut_shape[0])-t), E=gate_shape[0], K=gate_shape[1];
        \\uint tid=sg*32+lane;
        \\float a[4]={};
        \\if(!(K&7)) {
        \\    for(uint k=tid*8;k<K;k+=1024) {
        \\        uint4 w=*reinterpret_cast<const device uint4*>(gate+e*K+k);
        \\        float4 lo=float4(as_type<bfloat4>(w.xy)), hi=float4(as_type<bfloat4>(w.zw));
        \\        for(uint r=0;r<4;r++) if(r<n) {
        \\            uint4 x=*reinterpret_cast<const device uint4*>(shortcut+(t+r)*K+k);
        \\            a[r]+=dot(float4(as_type<bfloat4>(x.xy)),lo)+dot(float4(as_type<bfloat4>(x.zw)),hi);
        \\        }
        \\    }
        \\} else {
        \\    for(uint k=tid*4;k<K;k+=512) {
        \\        float4 w=float4(*reinterpret_cast<const device bfloat4*>(gate+e*K+k));
        \\        for(uint r=0;r<4;r++) if(r<n)
        \\            a[r]+=dot(float4(*reinterpret_cast<const device bfloat4*>(shortcut+(t+r)*K+k)),w);
        \\    }
        \\}
        \\threadgroup float red[4][4];
        \\for(uint r=0;r<4;r++) {
        \\    float v=simd_sum(a[r]);
        \\    if(!lane) red[r][sg]=v;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(tid<n) logits[(t+tid)*E+e]=(red[tid][0]+red[tid][1])+(red[tid][2]+red[tid][3]);
    ;

    pub const gate_mma_source =
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint T=shortcut_shape[0], E=gate_shape[0], K=gate_shape[1];
        \\uint t=threadgroup_position_in_grid.y*16, e=threadgroup_position_in_grid.x*32;
        \\uint tid=sg*32+lane, row=tid/8, col=tid%8*4;
        \\threadgroup float A_s[16][32], B_s[32][32];
        \\simdgroup_float8x8 acc[2];
        \\for(uint j=0;j<2;j++)
        \\    acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        \\uint k=0;
        \\do {
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    *reinterpret_cast<threadgroup float4*>(&A_s[row][col])=k+col<K ?
        \\        float4(*reinterpret_cast<const device bfloat4*>(shortcut+size_t(min(t+row,T-1))*K+k+col)):float4(0);
        \\    for(uint h=0;h<32;h+=16)
        \\        *reinterpret_cast<threadgroup float4*>(&B_s[row+h][col])=k+col<K ?
        \\            float4(*reinterpret_cast<const device bfloat4*>(gate+min(e+row+h,E-1)*K+k+col)):float4(0);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    #pragma clang loop unroll(disable)
        \\    for(uint d=0;d<32;d+=8) {
        \\        simdgroup_float8x8 a,b;
        \\        simdgroup_load(a,&A_s[sg/2*8][d],32);
        \\        for(uint j=0;j<2;j++) {
        \\            simdgroup_load(b,&B_s[sg%2*16+j*8][d],32,ulong2(0),true);
        \\            simdgroup_multiply_accumulate(acc[j],a,b,acc[j]);
        \\        }
        \\    }
        \\} while((k+=32)<K);
        \\threadgroup float C_s[16][32];
        \\for(uint j=0;j<2;j++) simdgroup_store(acc[j],&C_s[sg/2*8][sg%2*16+j*8],32);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint r=sg;r<16;r+=4) if(t+r<T && e+lane<E)
        \\    logits[size_t(t+r)*E+e+lane]=C_s[r][lane];
    ;

    pub const router_source =
        \\uint lane=thread_index_in_simdgroup,t=threadgroup_position_in_grid.y;
        \\uint n=uint(NUM_EXPERTS),topk=uint(TOPK);
        \\float keys[16];
        \\#pragma unroll
        \\for(uint i=0;i<16;i++){
        \\    uint e=i*32+lane;
        \\    float v=e<n?logits[size_t(t)*n+e]:0.f;
        \\    float key=e<n?(BIAS_ON_LOGITS?v:1.f/(1.f+precise::exp(-v)))+bias[e]:-INFINITY;
        \\    keys[i]=isnan(key)?INFINITY:key;
        \\}
        \\uint selected=0,used=0;
        \\for(uint k=0;k<topk;k++){
        \\    float best=-INFINITY;
        \\    #pragma unroll
        \\    for(uint i=0;i<16;i++) best=max(best,keys[i]);
        \\    float peak=simd_max(best);
        \\    // An explicit mask distinguishes a live -inf from a consumed key.
        \\    uint matches=0;
        \\    #pragma unroll
        \\    for(uint i=0;i<16;i++) if(keys[i]==peak) matches|=1u<<i;
        \\    uint winner=simd_min(min(n,32u*ctz(matches&~used)+lane));
        \\    if(lane==(winner&31)) used|=1u<<(winner/32);
        \\    #pragma unroll
        \\    for(uint i=0;i<16;i++) if(winner==i*32+lane) keys[i]=-INFINITY;
        \\    if(lane==k) selected=winner;
        \\}
        \\// One lane per rank. Preserve the serial normalization order.
        \\float score=1.f/(1.f+precise::exp(-logits[size_t(t)*n+selected]));
        \\float sum=0;
        \\for(uint k=0;k<topk;k++) sum+=simd_shuffle(score,ushort(k));
        \\if(lane<topk){
        \\    ids[size_t(t)*topk+lane]=selected;
        \\    weights[size_t(t)*topk+lane]=score/sum*as_type<float>(ROUTED_SCALE);
        \\}
    ;

    pub const expert_source =
        \\uint lane=thread_index_in_simdgroup,col=2*threadgroup_position_in_grid.x;
        \\uint slot=threadgroup_position_in_grid.y;
        \\uint K=x_shape[1],N=w_shape[1],blocks=K/32;
        \\bool fuse=UP;
        \\size_t base=size_t(ids[slot])*N;
        \\size_t bank=base*(K/2);
        \\size_t a=size_t(fuse?slot/uint(TOPK):slot)*K;
        \\size_t dst=size_t(slot)*N;
    ++ "\n" ++ lossless.decodeBody("exponent[c]=scales[(base+row)*blocks+b+lane];");

    // 256 threads per token, up to 8 columns/thread (D <= 2048, covering Nano 768 and Flash 1536).
    // When TOPK == 0, `values` is already weighted/mixed [tokens, D] (e.g. from MXFP4 NAX prefill).
    pub const mix_source =
        \\uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;
        \\size_t t=threadgroup_position_in_grid.y, d=D/4, topk=TOPK;
        \\const device float4* src=reinterpret_cast<const device float4*>(values);
        \\const device bfloat4* scale=reinterpret_cast<const device bfloat4*>(norm);
        \\device bfloat4* dst=reinterpret_cast<device bfloat4*>(out);
        \\threadgroup float partial[8];
        \\bfloat4 v[2];
        \\uint base=sg*32+lane;
        \\float ss=0;
        \\#pragma unroll
        \\for(uint i=0;i<2;i++) {
        \\    uint c=base+i*256;
        \\    float4 sum=0;
        \\    if(c<d) {
        \\        if(TOPK==0) sum=src[t*d+c];
        \\        else {
        \\            #pragma clang loop unroll_count(10)
        \\            for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*topk+k],src[(t*topk+k)*d+c],sum);
        \\        }
        \\    }
        \\    v[i]=bfloat4(sum);
        \\    float4 x=float4(v[i]);
        \\    ss+=dot(x,x);
        \\}
        \\float subtotal=simd_sum(ss);
        \\if(!lane) partial[sg]=subtotal;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float total=simd_sum(lane<8 ? partial[lane] : 0.f);
        \\float inv=precise::rsqrt(total/float(D)+eps[0]);
        \\#pragma clang loop unroll(full)
        \\for(uint i=0;i<2;i++) {
        \\    uint c=base+i*256;
        \\    if(c<d) {
        \\        bfloat4 raw=bfloat4(float4(bfloat4(float4(v[i])*inv))*float4(scale[c]));
        \\        dst[t*d+c]=ROTATE ? rotate_bf16(raw,c*4,lane) : raw;
        \\    }
        \\}
    ;
    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_router", .source = router_source, .inputs = &.{ input("logits", .float32), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32) }, .params = &.{
            .{ .name = "NUM_EXPERTS", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROUTED_SCALE", .kind = .fc_int },
            .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
        } },
        .{ .name = "sushi_m5_expert", .source = expert_source, .header = lossless.fp4_header, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &.{
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
            .{ .name = "UP", .kind = .fc_bool },
        } },
        .{ .header = mlp.rotation_header, .name = "sushi_m5_mix_norm", .source = mix_source, .inputs = &.{ input("values", .float32), input("weights", .float32), input("norm", .bfloat16), input("eps", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{
            .{ .name = "ROTATE", .kind = .fc_bool },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
        } },
        .{ .name = "sushi_m5_gate_logits", .source = gate_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16) }, .outputs = &.{output("logits", .float32)}, .params = &.{} },
        .{ .name = "sushi_m5_gate_logits_mma", .source = gate_mma_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16) }, .outputs = &.{output("logits", .float32)}, .params = &.{} },
    };
};

pub const mxfp4_nax = struct {
    pub const quant_source =
        \\uint i=thread_position_in_grid.x;
        \\float v=float(x[i]);
        \\float sx=precise::divide(simd_max(abs(v)),127.0f);
        \\q[i]=sx==0 ? 0 : int8_t(rint(clamp(precise::divide(v,sx),-127.0f,127.0f)));
        \\if(thread_index_in_simdgroup==0) scales[i/32]=sx;
    ;

    // One histogram per batch. A flattened slot encodes both token and rank.
    // Only bucket placement uses atomics. Both projections reuse the same permutation.
    pub const sort_source =
        \\threadgroup atomic_uint cursor[512];
        \\threadgroup uint2 totals[17];
        \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
        \\uint capacity=min(count,(count+63)/64+uint(EXPERTS)-1);
        \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=e;i<count;i+=512)
        \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
        \\uint2 size=uint2(n,(n+63)/64);
        \\uint2 base=simd_prefix_exclusive_sum(size);
        \\if(lane==31) totals[sg]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<sg;i++) base+=totals[i];
        \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
        \\for(uint j=0;j<size.y;j++){
        \\    uint i=3*(base.y+j);
        \\    windows[i]=e;
        \\    windows[i+1]=base.x+64*j;
        \\    windows[i+2]=min(64u,n-64*j);
        \\}
        \\if(e==511) totals[16]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
        \\for(uint i=e;i<count;i+=512){
        \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\    slots[pos]=i;
        \\}
    ;

    pub const gemm_header =
        \\using namespace mpp::tensor_ops;
        \\constant int8_t MXFP4_I8_LUT[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        \\inline uint unpack4(ushort v){
        \\    return as_type<uint>(char4(MXFP4_I8_LUT[v&15],MXFP4_I8_LUT[(v>>4)&15],
        \\                               MXFP4_I8_LUT[(v>>8)&15],MXFP4_I8_LUT[v>>12]));
        \\}
        \\inline float4 weight_scale(uchar4 e){
        \\    return as_type<float4>(select(uint4(e)<<23,uint4(0x00400000u),uint4(e)==0));
        \\}
        \\inline float4 relu2(float4 v,float limit){
        \\    float4 c=limit*precise::tanh(float4(bfloat4(v))/limit);
        \\    float4 r=max(float4(bfloat4(c)),0.0f);
        \\    return float4(bfloat4(r*r));
        \\}
    ;

    // A 64x64 group has eight 16x32 MPP tiles. Each K=32 dot is bounded by
    // 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
    // activation scales, so combining their integer sums would lose precision.
    pub const gemm_source =
        \\uint win=threadgroup_position_in_grid.y*3, live=windows[win+2];
        \\if(!live) return;
        \\uint start=windows[win+1], N=w_shape[1], K=x_shape[1], blocks=K/32;
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
        \\uint m=(sg>>1)*16, row=m+oy;
        \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
        \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
        \\size_t bank=size_t(windows[win])*N+tile;
        \\threadgroup uint bT_tg[2][8][2][32];
        \\alignas(4) threadgroup uchar exps[2][64];
        \\constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\float4 acc[4]={};
        \\for(uint k=0;k<blocks;k++){
        \\    uint buf=k&1;
        \\    size_t wr=bank+(sg&3)*16+oy;
        \\    size_t p=wr*(K/2)+k*16+(sg>>2)*8+ox/2;
        \\    bT_tg[buf][sg][0][lane]=unpack4(*(const device ushort*)(w+p));
        \\    bT_tg[buf][sg][1][lane]=unpack4(*(const device ushort*)(w+p+8*(K/2)));
        \\    if(sg<2) exps[buf][sg*32+lane]=ws[(bank+sg*32+lane)*blocks+k];
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(m<live){
        \\        auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();
        \\        thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;
        \\        const device int8_t *x0=x+size_t(a0)*K+k*32+ox;
        \\        const device int8_t *x1=x+size_t(a1)*K+k*32+ox;
        \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
        \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<8;j++) bp[j]=bT_tg[buf][(j&4)+(sg&1)*2+((j>>1)&1)][j&1][lane];
        \\        op.run(left,right,c);
        \\        float s0=0.5f*xs[size_t(a0)*blocks+k], s1=0.5f*xs[size_t(a1)*blocks+k];
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<2;j++){
        \\            float4 sw=weight_scale(*(threadgroup uchar4*)(exps[buf]+col+16*j));
        \\            #pragma clang loop unroll(full)
        \\            for(uint i=0;i<4;i++){
        \\                acc[2*j][i]=fma(float(c[8*j+i]),s0*sw[i],acc[2*j][i]);
        \\                acc[2*j+1][i]=fma(float(c[8*j+4+i]),s1*sw[i],acc[2*j+1][i]);
        \\            }
        \\        }
        \\    }
        \\}
        \\if(m>=live) return;
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<2;j++){
        \\    uint r=row+j*8;
        \\    float4 lo=acc[j], hi=acc[j+2];
        \\    if(FUSE_ACT){
        \\        lo=relu2(lo,as_type<float>(CLAMP));
        \\        hi=relu2(hi,as_type<float>(CLAMP));
        \\        float4 v=max(lo,hi);
        \\        float peak=max(max(v.x,v.y),max(v.z,v.w));
        \\        peak=max(peak,simd_shuffle_xor(peak,1));
        \\        peak=max(peak,simd_shuffle_xor(peak,8));
        \\        float sx=precise::divide(peak,127.0f);
        \\        if(r<live){
        \\            size_t off=size_t(start+r)*N+tile+col;
        \\            if(ox==0) qs[off/32]=sx;
        \\            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));
        \\        }
        \\    }else if(r<live){
        \\        size_t off=size_t(slots[start+r])*N+tile+col;
        \\        *(device float4*)(pairs+off)=lo;
        \\        *(device float4*)(pairs+off+16)=hi;
        \\    }
        \\}
    ;

    pub const mix_source =
        \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
        \\float sum=0;
        \\for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*uint(TOPK)+k],pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
        \\out[i]=sum;
    ;

    pub const specs: []const custom.KernelSpec = &.{
        .{
            .name = "m5_mxfp4_quant_act_i8",
            .source = quant_source,
            .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
            .outputs = &.{ output("q", .int8), output("scales", .float32) },
            .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
        },
        .{
            .name = "m5_mxfp4_sort_routes",
            .source = sort_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
            .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_nax_i8_gemm",
            .nax = true,
            .header = gemm_header,
            .source = gemm_source,
            .inputs = &.{ input("x", .int8), input("xs", .float32), input("w", .uint8), input("ws", .uint8), input("slots", .uint32), input("windows", .uint32) },
            .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
            .params = &.{ .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int } },
        },
        .{
            .name = "m5_mxfp4_mix",
            .source = mix_source,
            .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
            .outputs = &.{output("out", .float32)},
            .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
        },
    };
};
