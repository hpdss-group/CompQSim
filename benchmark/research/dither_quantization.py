"""Finite-precision subtractive dither research codec front/back ends.

The native PFPL packer receives exactly representable integer indices with ABS=.5.
It MUST preserve them bitwise. Output is reconstructed only after decoding those
indices. This is a discrete PRNG experiment, not the ideal continuous theorem.
"""
from __future__ import annotations
import hashlib
import math
import struct
import numpy as np

HEADER=struct.Struct('<4sBBHQQQd')  # 40 bytes: magic,version,mode,reserved,count,key0,key1,Delta
MAGIC=b'DTHR'
MODES={'naive':1,'guarded':2}
MAX_INDEX=(1<<24)-1


def stage_key(case_hash,epsilon,mode,seed,stage):
    text=f'dither-v1|{case_hash}|{float(epsilon).hex()}|{mode}|{int(seed)}|{int(stage)}'
    return struct.unpack('<QQ',hashlib.sha256(text.encode()).digest()[:16])


def dither_values(count,delta,key):
    if not isinstance(count,int) or count<=0 or not math.isfinite(delta) or delta<=0:
        raise ValueError('positive finite dither geometry required')
    rng=np.random.Philox(key=np.asarray(key,dtype=np.uint64))
    raw=rng.random_raw(count)
    # Midpoints avoid endpoints. Finite 24-bit discrete dither is not continuous uniform.
    uniform=((raw>>np.uint64(40)).astype(np.float64)+.5)/(1<<24)-.5
    return uniform*delta


def delta_for(scalars,epsilon,mode):
    if mode not in MODES or not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError('known mode and positive finite ABS required')
    x=np.asarray(scalars,dtype=np.float64)
    if not x.size or not np.isfinite(x).all():raise ValueError('finite nonempty input required')
    limit=float(np.max(abs(x)))+epsilon
    if not math.isfinite(limit) or limit>=np.finfo(np.float32).max:
        raise ValueError('output range exceeds finite FP32 research domain')
    ceiling=np.nextafter(np.float32(limit),np.float32(np.inf),dtype=np.float32)
    guard=float(np.spacing(ceiling)) if mode=='guarded' else 0.
    if guard>=epsilon:raise ValueError('ABS too small for guarded FP32 reconstruction; unsupported, no silent clamp')
    delta=2*(epsilon-guard)
    if not math.isfinite(delta) or delta<=0:raise ValueError('invalid effective grid')
    return delta,guard


def encode_indices(state,epsilon,mode,key):
    x=np.asarray(state)
    if x.dtype!=np.complex64 or x.ndim!=1 or not x.size or not np.isfinite(x).all():
        raise ValueError('finite one-dimensional complex64 AoS state required')
    scalars=np.ascontiguousarray(x).view(np.float32).astype(np.float64)
    delta,guard=delta_for(scalars,epsilon,mode)
    d=dither_values(scalars.size,delta,key)
    scaled=(scalars+d)/delta
    if not np.isfinite(scaled).all() or np.max(abs(scaled))>MAX_INDEX-.5:
        raise ValueError('integer index exceeds exact FP32 range; unsupported, no saturation')
    integers=np.rint(scaled).astype(np.int64)
    packed=integers.astype(np.float32)
    if not np.array_equal(packed.astype(np.int64),integers):raise AssertionError('integer representation is inexact')
    header=HEADER.pack(MAGIC,1,MODES[mode],0,int(x.size),int(key[0]),int(key[1]),delta)
    return packed.view(np.complex64),header,dict(delta=delta,guard=guard,
        grid_fraction_of_2abs=delta/(2*epsilon),metadata_bytes=len(header),
        max_abs_index=int(np.max(abs(integers))),dither_bits=24)


def unpack_header(header):
    if not isinstance(header,bytes) or len(header)!=HEADER.size:raise ValueError('invalid dither header length')
    magic,version,mode,reserved,count,k0,k1,delta=HEADER.unpack(header)
    if magic!=MAGIC or version!=1 or mode not in MODES.values() or reserved!=0:
        raise ValueError('unsupported dither metadata')
    if count<=0 or count>(1<<24) or not math.isfinite(delta) or delta<=0:
        raise ValueError('invalid dither metadata geometry')
    return count,delta,(k0,k1)


def require_exact_indices(expected,decoded):
    if expected.dtype!=np.complex64 or decoded.dtype!=np.complex64 or expected.shape!=decoded.shape:
        raise AssertionError('PFPL index lane/shape changed')
    if not np.array_equal(expected.view(np.uint32),decoded.view(np.uint32)):
        raise AssertionError('PFPL changed integer index bit patterns; subtractive formula invalid')


def decode_indices(decoded,header):
    count,delta,key=unpack_header(header)
    q=np.asarray(decoded)
    if q.dtype!=np.complex64 or q.ndim!=1 or q.size!=count or not np.isfinite(q).all():
        raise ValueError('decoded integer payload has wrong shape/type')
    integers=q.view(np.float32).astype(np.float64)
    if np.max(abs(integers))>MAX_INDEX or not np.array_equal(integers,np.rint(integers)):
        raise ValueError('decoded payload is not an exact index lattice')
    d=dither_values(2*count,delta,key)
    reconstructed=integers*delta-d
    out=reconstructed.astype(np.float32).view(np.complex64)
    if not np.isfinite(out).all():raise ValueError('FP32 output overflow')
    return out
