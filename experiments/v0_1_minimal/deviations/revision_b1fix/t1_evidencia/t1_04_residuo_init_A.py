"""T1 paso 4: cuantifica el 'residuo FP32 de la init de A' en B1.
En B1, lora_A nace en FP32 (kaiming_uniform, a=sqrt(5) -> U(-b, b), b = 1/sqrt(d_in)) y NO se redondea a BF16
antes del primer paso; el forward usa rtn(A0) pero el paso parte de A0. Tras el 1er paso p = rtn(A0 + d).
Aqui: fraccion de coordenadas donde rtn(A0 + d) != rtn(rtn(A0) + d) (lo que daria un B1 'puro'), con
|d| = lr = 1.5e-4 (primer paso de Adam: m_hat/sqrt(v_hat) = +-1, peso decaido despreciable).
Python estandar, sin torch: bf16 RTN-even emulado con struct sobre el patron fp32.
"""
import random
import struct

LR = 1.5e-4
D_IN = 896  # Qwen2.5-0.5B hidden_size
N = 400000
random.seed(12345)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def rtn_bf16(x):
    """FP32 -> BF16 round-to-nearest-even, devuelto como float."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (b >> 16) & 1
    b = (b + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


bound = 1.0 / (D_IN ** 0.5)
diff = 0
sub_half = 0
for _ in range(N):
    a0 = f32(random.uniform(-bound, bound))
    s = random.choice((-1.0, 1.0))
    d = s * LR
    impuro = rtn_bf16(f32(a0 + d))
    puro = rtn_bf16(f32(rtn_bf16(a0) + d))
    if impuro != puro:
        diff += 1
    # |d| < media ulp BF16 de a0?
    if abs(a0) > 0:
        import math
        ulp = 2.0 ** (math.floor(math.log2(abs(a0))) - 7)
        if abs(d) < 0.5 * ulp:
            sub_half += 1
print(f"N={N} bound={bound:.5f}")
print(f"fraccion donde B1 'impuro' (init FP32 sin redondear) != B1 'puro' tras el 1er paso: {diff / N:.4f}")
print(f"fraccion de coordenadas de A con |d|=lr < media ulp BF16 en el 1er paso: {sub_half / N:.4f}")
