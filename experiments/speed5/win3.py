# A SCUNet block as: one kernel per 8x8 window (split, attention, network) on the matrix units, the framework's 3x3 convolutions, one joining kernel
import torch
SRC='''#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
#pragma METAL fp math_mode(relaxed)
typedef threadgroup half* TG; typedef device half* DV;
#define BAR simdgroup_barrier(mem_flags::mem_threadgroup);
// out[n][o] = left[n][i] * right[o][i] (+ bias). Rows are pixels.
template<int N,int I,int O,typename L,typename F> inline void mul(L left,DV right,F f){
  constexpr auto d=matmul2d_descriptor(N,O,I,false,true,false,matmul2d_descriptor::mode::multiply); matmul2d<d,execution_simdgroup> op;
  tensor<remove_pointer_t<L>,extents<int,I,N>,tensor_inline> A(left,extents<int,I,N>()); tensor<device half,extents<int,I,O>,tensor_inline> B(right,extents<int,I,O>());
  auto c=op.template get_destination_cooperative_tensor<decltype(A),decltype(B),half>(); op.run(A,B,c);
  _Pragma("clang loop unroll(full)") for(ushort i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){ auto p=c.get_multidimensional_index(i); f(p[1],p[0],c[i]); } }
inline half gelu(half v){ float x=v,z=abs(x)*0.70710678f,t=1.0f/(1.0f+0.3275911f*z);
  float e=1.0f-t*(0.254829592f+t*(-0.284496736f+t*(1.421413741f+t*(-1.453152027f+t*1.061405429f))))*exp(-z*z); return half(0.5f*x*(1.0f+copysign(e,x))); }
inline void normrow(threadgroup half4*a,threadgroup half4*b,device half4*g,int G){ float m=0,s=0;
  for(int k=0;k<G;k++) m+=dot(float4(a[k]),float4(1)); m/=4*G; for(int k=0;k<G;k++){float4 q=float4(a[k])-m; s+=dot(q,q);} float q=rsqrt(s/(4*G)+1e-5f);
  for(int k=0;k<G;k++) b[k]=half4((float4(a[k])-m)*q*float4(g[k])+float4(g[G+k])); }
template<int C> kernel void window(DV x,DV a,DV out,DV conv,DV convb,DV ln1,DV qkv,DV qkvb,DV rel,DV lin,DV linb,
    constant uint&h,constant uint&w,constant uint&shift,uint g[[threadgroup_position_in_grid]],uint l[[thread_index_in_threadgroup]]){
  threadgroup half t[64*C],n[64*C],q[64*32],k[64*32],v[64*32],m[16*(2*C>64?2*C:64)]; const uint wy=g/(w/8),wx=g%(w/8);
  #define AT(p) ((((wy*8+(p)/8+shift)%h)*w+(wx*8+(p)%8+shift)%w))
  for(int s=0;s<64;s+=16){
    { const uint p=l/2,half_=(l&1)*(C/4); device half4*i=(device half4*)(x+AT(s+p)*2*C)+half_; threadgroup half4*o=(threadgroup half4*)(m+p*2*C)+half_; for(int z=0;z<C/4;z++) o[z]=i[z]; } BAR
    mul<16,2*C,2*C>(&m[0],conv,[&](int p,int c,half z){ z+=convb[c]; if(c<C) a[AT(s+p)*C+c]=z; else t[(s+p)*C+c-C]=z; }); BAR }
  for(uint p=l;p<64;p+=32) normrow((threadgroup half4*)(t+p*C),(threadgroup half4*)(n+p*C),(device half4*)ln1,C/4); BAR
  const bool edgeY=shift&&wy==h/8-1,edgeX=shift&&wx==w/8-1;
  for(int e=0;e<C/32;e++){
    for(int s=0;s<64;s+=16){
      mul<16,C,96>(&n[s*C],qkv+e*96*C,[&](int p,int c,half z){ z+=qkvb[e*96+c]; if(c<32) q[(s+p)*32+c]=z; else if(c<64) k[(s+p)*32+c-32]=z; else v[(s+p)*32+c-64]=z; }); } BAR
    device half4*rb=(device half4*)(rel+e*4096);
    for(int s=0;s<64;s+=16){
      { constexpr auto d=matmul2d_descriptor(16,64,32,false,true,false,matmul2d_descriptor::mode::multiply); matmul2d<d,execution_simdgroup> op;
        tensor<threadgroup half,extents<int,32,16>,tensor_inline> A(&q[s*32],extents<int,32,16>()); tensor<threadgroup half,extents<int,32,64>,tensor_inline> B(&k[0],extents<int,32,64>());
        auto c=op.template get_destination_cooperative_tensor<decltype(A),decltype(B),half>(); op.run(A,B,c);
        _Pragma("clang loop unroll(full)") for(ushort i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){ auto p=c.get_multidimensional_index(i); m[p[1]*64+p[0]]=c[i]; } BAR }
      { const uint r=l/2,o=(l&1)*8,R=s+r; threadgroup half4*M=(threadgroup half4*)(m+r*64); float4 z[8]; float top=-INFINITY;   // two threads share a row
        for(uint j=0;j<8;j++){ z[j]=float4(M[o+j])*0.1767766952966369f+float4(rb[R*16+o+j]); uint4 d=(R^((o+j)*4))^uint4(0,1,2,3); bool4 no=(edgeY&&true)&(bool4)(d&32)|(edgeX&&true)&(bool4)(d&4); z[j]=select(z[j],float4(-INFINITY),no); top=max(top,max(max(z[j].x,z[j].y),max(z[j].z,z[j].w))); }
        top=max(top,simd_shuffle_xor(top,1)); float u=0; for(uint j=0;j<8;j++){ z[j]=exp(z[j]-top); u+=dot(z[j],float4(1)); } u+=simd_shuffle_xor(u,1); u=1/u; for(uint j=0;j<8;j++) M[o+j]=half4(z[j]*u); } BAR
      { constexpr auto d=matmul2d_descriptor(16,32,64,false,false,false,matmul2d_descriptor::mode::multiply); matmul2d<d,execution_simdgroup> op;
        tensor<threadgroup half,extents<int,64,16>,tensor_inline> A(&m[0],extents<int,64,16>()); tensor<threadgroup half,extents<int,32,64>,tensor_inline> B(&v[0],extents<int,32,64>());
        auto c=op.template get_destination_cooperative_tensor<decltype(A),decltype(B),half>(); op.run(A,B,c); BAR
        _Pragma("clang loop unroll(full)") for(ushort i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){ auto p=c.get_multidimensional_index(i); m[p[1]*32+p[0]]=c[i]; } BAR }
      mul<16,32,C>(&m[0],lin+e*32*C,[&](int p,int c,half z){ t[(s+p)*C+c]+=z+(e?half(0):linb[c]); }); BAR } }
  for(uint p=l;p<64;p+=32){ device half4*o=(device half4*)(out+AT(p)*C); threadgroup half4*i=(threadgroup half4*)(t+p*C); for(int z=0;z<C/4;z++) o[z]=i[z]; } }
template<int C> kernel void join(DV a,DV y,DV r,DV x,DV out,DV ln2,DV up,DV upb,DV down,DV downb,DV conv,DV convb,uint g[[threadgroup_position_in_grid]],uint l[[thread_index_in_threadgroup]]){
  threadgroup half m[16*4*C],t[16*C],n[16*C]; const uint b=g*16;
  if(l<16){ device half4*R=(device half4*)(r+(b+l)*C); threadgroup half4*T=(threadgroup half4*)(t+l*C); for(int k=0;k<C/4;k++) T[k]=R[k]; normrow(T,(threadgroup half4*)(n+l*C),(device half4*)ln2,C/4); } BAR
  mul<16,C,4*C>(&n[0],up,[&](int p,int c,half z){ m[p*4*C+c]=gelu(z+upb[c]); }); BAR
  mul<16,4*C,C>(&m[0],down,[&](int p,int c,half z){ t[p*C+c]+=z+downb[c]; }); BAR
  if(l<16){ threadgroup half4*o=(threadgroup half4*)(m+l*2*C),*T=(threadgroup half4*)(t+l*C); device half4*A=(device half4*)(a+(b+l)*C),*Y=(device half4*)(y+(b+l)*C); for(int k=0;k<C/4;k++){ o[k]=A[k]+Y[k]; o[C/4+k]=T[k]; } } BAR
  mul<16,2*C,2*C>(&m[0],conv,[&](int p,int c,half z){ out[(b+p)*2*C+c]=z+convb[c]+x[(b+p)*2*C+c]; }); }
#define SIZE(C) template [[host_name("window" #C)]] kernel void window<C>(DV,DV,DV,DV,DV,DV,DV,DV,DV,DV,DV,constant uint&,constant uint&,constant uint&,uint,uint); \\
 template [[host_name("join" #C)]] kernel void join<C>(DV,DV,DV,DV,DV,DV,DV,DV,DV,DV,DV,DV,uint,uint);
SIZE(32) SIZE(64)
'''
lib=None; cl=torch.channels_last
def L():
    global lib
    if lib is None: lib=torch.mps.compile_shader(SRC)
    return lib
def pack(b):
    t=b.trans_block; m=t.msa; C=b.trans_dim; W=lambda l:l.weight.detach().reshape(l.weight.shape[0],-1).contiguous(); B=lambda l:l.bias.detach().contiguous(); N=lambda l:torch.cat((l.weight.detach(),l.bias.detach()))
    lin=W(m.linear).view(C,C//32,32).permute(1,0,2).contiguous()
    return (W(b.conv1_1),B(b.conv1_1),N(t.ln1),W(m.embedding_layer).view(3,C//32,32,C).transpose(0,1).contiguous(),B(m.embedding_layer).view(3,C//32,32).transpose(0,1).contiguous(),m.relative_embedding().contiguous(),lin,B(m.linear)),(N(t.ln2),W(t.mlp[0]),B(t.mlp[0]),W(t.mlp[2]),B(t.mlp[2]),W(b.conv1_2),B(b.conv1_2))
def block(b,x):
    C=b.trans_dim; h,w=x.shape[2:]; d=b.__dict__
    if '_win3' not in d: d['_win3']=pack(b)
    p1,p2=d['_win3']; new=lambda c:torch.empty((1,c,h,w),device=x.device,dtype=x.dtype,memory_format=cl); a,r,out=new(C),new(C),new(2*C)
    getattr(L(),f'window{C}')(x,a,r,*p1,h,w,0 if b.trans_block.msa.type=='W' else 4,threads=h*w//2,group_size=32)
    y=b.conv_block(a).contiguous(memory_format=cl)
    getattr(L(),f'join{C}')(a,y,r,x,out,*p2,threads=h*w*2,group_size=32)
    return out
