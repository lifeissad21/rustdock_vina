// Adapted from vina-multicore-benchmark/metal/grid_score.metal.
// Vina scoring formulas derive from the preserved Apache-2.0 AutoDock Vina source.
#include <metal_stdlib>
using namespace metal;

#ifndef RD_MAX_ATOMS
#define RD_MAX_ATOMS 64
#endif
#ifndef RD_MAX_TORSIONS
#define RD_MAX_TORSIONS 8
#endif
#define RD_MAX_DOF (6 + RD_MAX_TORSIONS)
#define RD_HESSIAN_SIZE (RD_MAX_DOF * (RD_MAX_DOF + 1) / 2)

struct GridParams {
    uint dimX;
    uint dimY;
    uint dimZ;
    uint mapCount;
    uint atomCount;
    uint poseCount;
    float spacing;
    float invSpacing;
    float slope;
    float originX;
    float originY;
    float originZ;
    float curlV;
    uint mapStride;
    uint zStride;
    uint padding0;
};

struct AtomData {
    float x;
    float y;
    float z;
    // Low 8 bits: affinity map index; bits 8..15: ancestor torsion bitmask.
    uint packedMeta;
};

struct SearchParams {
    uint lanes;
    uint steps;
    uint seed;
    uint localSteps;
    uint torsionCount;
    uint pairCount;
    float centerX;
    float centerY;
    float centerZ;
    float padding0;
    float spanX;
    float spanY;
    float spanZ;
    float translationMutation;
    float rotationMutation;
    float temperature;
    float gradientStep;
    float padding1;
};

struct TorsionData {
    uint parent;
    uint child;
    uint maskLow;
    uint maskHigh;
};

struct PairData {
    uint a;
    uint b;
    float optimalDistance;
    // bit 0: hydrophobic pair
    // bit 1: hydrogen-bond pair
    // bits 8..15: torsions containing atom a but not atom b (+ sign)
    // bits 16..23: torsions containing atom b but not atom a (- sign)
    uint flags;
};

inline float evalGridAtom(
    device const float* maps,
    constant GridParams& params,
    float3 location,
    uint mapIndex,
    thread float3& outGrad
) {
    const float3 origin = float3(params.originX, params.originY, params.originZ);
    const float3 s = (location - origin) * params.invSpacing;
    const float3 maxDim = float3(
        float(params.dimX - 1u),
        float(params.dimY - 1u),
        float(params.dimZ - 1u)
    );
    const float3 clamped = clamp(s, 0.0f, maxDim);
    const float3 miss = abs(s - clamped);
    const float3 region = select(
        select(float3(0.0f), float3(1.0f), s >= maxDim),
        float3(-1.0f),
        s < 0.0f
    );

    const uint x0 = min(uint(clamped.x), params.dimX - 2u);
    const uint y0 = min(uint(clamped.y), params.dimY - 2u);
    const uint z0 = min(uint(clamped.z), params.dimZ - 2u);
    const float3 f = clamp(clamped - float3(x0, y0, z0), 0.0f, 1.0f);

    const uint idx000 = mapIndex * params.mapStride + x0 + y0 * params.dimX + z0 * params.zStride;
    const uint idx010 = idx000 + params.dimX;
    const uint idx001 = idx000 + params.zStride;
    const uint idx011 = idx010 + params.zStride;

    const float f000 = maps[idx000];
    const float f100 = maps[idx000 + 1u];
    const float f010 = maps[idx010];
    const float f110 = maps[idx010 + 1u];
    const float f001 = maps[idx001];
    const float f101 = maps[idx001 + 1u];
    const float f011 = maps[idx011];
    const float f111 = maps[idx011 + 1u];

    // Factored 1D-lerp trilinear interpolation for value and partial derivatives (~11 FMAs).
    const float d00 = f100 - f000;
    const float d10 = f110 - f010;
    const float d01 = f101 - f001;
    const float d11 = f111 - f011;

    const float c00 = fma(f.x, d00, f000);
    const float c10 = fma(f.x, d10, f010);
    const float c01 = fma(f.x, d01, f001);
    const float c11 = fma(f.x, d11, f011);

    const float dy0 = c10 - c00;
    const float dy1 = c11 - c01;
    const float c0 = fma(f.y, dy0, c00);
    const float c1 = fma(f.y, dy1, c01);

    const float dx0 = fma(f.y, d10 - d00, d00);
    const float dx1 = fma(f.y, d11 - d01, d01);

    const float gz = c1 - c0;
    float value = fma(f.z, gz, c0);
    float3 gradient = float3(
        fma(f.z, dx1 - dx0, dx0),
        fma(f.z, dy1 - dy0, dy0),
        gz
    );

    if (value > 0.0f) {
        const float curl = params.curlV / (params.curlV + value);
        value *= curl;
        gradient *= curl * curl;
    }

    outGrad = gradient * params.invSpacing + params.slope * region;
    return value + (params.slope * params.spacing) * (miss.x + miss.y + miss.z);
}

inline float evalGridAtomEnergyOnly(
    device const float* maps,
    constant GridParams& params,
    float3 location,
    uint mapIndex
) {
    const float3 origin = float3(params.originX, params.originY, params.originZ);
    const float3 s = (location - origin) * params.invSpacing;
    const float3 maxDim = float3(
        float(params.dimX - 1u),
        float(params.dimY - 1u),
        float(params.dimZ - 1u)
    );
    const float3 clamped = clamp(s, 0.0f, maxDim);
    const float3 miss = abs(s - clamped);

    const uint x0 = min(uint(clamped.x), params.dimX - 2u);
    const uint y0 = min(uint(clamped.y), params.dimY - 2u);
    const uint z0 = min(uint(clamped.z), params.dimZ - 2u);
    const float3 f = clamp(clamped - float3(x0, y0, z0), 0.0f, 1.0f);

    const uint idx000 = mapIndex * params.mapStride + x0 + y0 * params.dimX + z0 * params.zStride;
    const uint idx010 = idx000 + params.dimX;
    const uint idx001 = idx000 + params.zStride;
    const uint idx011 = idx010 + params.zStride;

    const float c00 = fma(f.x, maps[idx000 + 1u] - maps[idx000], maps[idx000]);
    const float c10 = fma(f.x, maps[idx010 + 1u] - maps[idx010], maps[idx010]);
    const float c01 = fma(f.x, maps[idx001 + 1u] - maps[idx001], maps[idx001]);
    const float c11 = fma(f.x, maps[idx011 + 1u] - maps[idx011], maps[idx011]);

    const float c0 = fma(f.y, c10 - c00, c00);
    const float c1 = fma(f.y, c11 - c01, c01);

    float value = fma(f.z, c1 - c0, c0);
    if (value > 0.0f) {
        value *= params.curlV / (params.curlV + value);
    }
    return value + (params.slope * params.spacing) * (miss.x + miss.y + miss.z);
}

kernel void scorePoses(
    device const float* maps [[buffer(0)]],
    constant AtomData* atoms [[buffer(1)]],
    device const packed_float4* translations [[buffer(2)]],
    device packed_float4* scores [[buffer(3)]],
    constant GridParams& params [[buffer(4)]],
    uint pose [[thread_position_in_grid]]
) {
    if (pose >= params.poseCount) return;

    const float3 translation = translations[pose].xyz;
    float energy = 0.0f;
    float3 totalGradient = 0.0f;

    for (uint atomIndex = 0; atomIndex < params.atomCount; ++atomIndex) {
        const AtomData atom = atoms[atomIndex];
        const float3 location = float3(atom.x, atom.y, atom.z) + translation;
        const uint mapIndex = min(atom.packedMeta & 0xffu, params.mapCount - 1u);
        float3 grad;
        energy += evalGridAtom(maps, params, location, mapIndex, grad);
        totalGradient += grad;
    }

    scores[pose] = packed_float4(totalGradient, energy);
}

inline uint randomUInt(thread uint& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline float randomUnit(thread uint& state) {
    return float(randomUInt(state) & 0x00ffffffu) * (1.0f / float(0x01000000u));
}

inline float randomNormal(thread uint& state) {
    const float u1 = max(randomUnit(state), 1e-7f);
    const float u2 = randomUnit(state);
    return sqrt(-2.0f * log(u1)) * cos(2.0f * M_PI_F * u2);
}

inline float3 randomInsideSphere(thread uint& state) {
    for (;;) {
        const float3 value = float3(randomUnit(state), randomUnit(state), randomUnit(state)) * 2.0f - 1.0f;
        if (dot(value, value) < 1.0f) return value;
    }
}

inline float4 quaternionMultiply(float4 a, float4 b) {
    return float4(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz)
    );
}

inline float3x3 quaternionToMatrix(float4 q) {
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;
    return float3x3(
        float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy)),
        float3(2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)),
        float3(2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy))
    );
}

inline float3 rotateAroundAxis(float3 point, float3 axisPoint, float3 axis, float c, float s, float oneMinusC) {
    const float3 relative = point - axisPoint;
    return axisPoint + relative * c + cross(axis, relative) * s + axis * (dot(axis, relative) * oneMinusC);
}

inline void buildFlexibleCoordinates(
    constant AtomData* atoms,
    constant TorsionData* torsions,
    thread const float* angles,
    uint atomCount,
    uint torsionCount,
    thread packed_float3* coordinates,
    thread float3* torsionAxis,
    thread float3* torsionMoment
) {
    for (uint atom = 0; atom < atomCount; ++atom) {
        const AtomData a = atoms[atom];
        coordinates[atom] = packed_float3(a.x, a.y, a.z);
    }
    for (uint torsionIndex = 0; torsionIndex < torsionCount; ++torsionIndex) {
        const TorsionData torsion = torsions[torsionIndex];
        const float3 axisPoint = float3(coordinates[torsion.parent]);
        const float3 axis = normalize(float3(coordinates[torsion.child]) - axisPoint);
        torsionAxis[torsionIndex] = axis;
        torsionMoment[torsionIndex] = cross(axisPoint, axis);
        float c;
        const float s = sincos(angles[torsionIndex], c);
        const float oneMinusC = 1.0f - c;

        uint maskLo = torsion.maskLow;
        while (maskLo != 0u) {
            const uint atom = ctz(maskLo);
            maskLo &= maskLo - 1u;
            coordinates[atom] = packed_float3(
                rotateAroundAxis(float3(coordinates[atom]), axisPoint, axis, c, s, oneMinusC)
            );
        }
        uint maskHi = torsion.maskHigh;
        while (maskHi != 0u) {
            const uint atom = 32u + ctz(maskHi);
            maskHi &= maskHi - 1u;
            coordinates[atom] = packed_float3(
                rotateAroundAxis(float3(coordinates[atom]), axisPoint, axis, c, s, oneMinusC)
            );
        }
    }
}

inline float scoreFlexibleEnergyOnly(
    device const float* maps,
    constant AtomData* atoms,
    thread const packed_float3* coordinates,
    constant PairData* pairs,
    float3 position,
    float4 orientation,
    constant GridParams& params,
    constant SearchParams& search
) {
    const float3x3 rot = quaternionToMatrix(orientation);
    float energy = 0.0f;

    for (uint index = 0; index < search.pairCount; ++index) {
        const PairData pair = pairs[index];
        const float3 delta = float3(coordinates[pair.a]) - float3(coordinates[pair.b]);
        const float r2 = dot(delta, delta);
        if (r2 >= 64.0f || r2 < 1e-12f) continue;
        const float invDist = rsqrt(r2);
        const float d = r2 * invDist - pair.optimalDistance;
        const float g1 = d * 2.0f;
        const float g2 = (d - 3.0f) * 0.5f;
        const float gauss1 = exp(-(g1 * g1));
        const float gauss2 = exp(-(g2 * g2));
        const float rep = min(d, 0.0f);
        float pairEnergy = -0.035579f * gauss1 - 0.005156f * gauss2 + 0.840245f * (rep * rep);
        if ((pair.flags & 1u) != 0u) {
            pairEnergy -= 0.035069f * clamp(1.5f - d, 0.0f, 1.0f);
        }
        if ((pair.flags & 2u) != 0u) {
            pairEnergy -= 0.587439f * clamp(d * (-1.0f / 0.7f), 0.0f, 1.0f);
        }
        if (pairEnergy > 0.0f) {
            pairEnergy *= params.curlV / (params.curlV + pairEnergy);
        }
        energy += pairEnergy;
    }

    for (uint atomIndex = 0; atomIndex < params.atomCount; ++atomIndex) {
        const uint mapIndex = min(atoms[atomIndex].packedMeta & 0xffu, params.mapCount - 1u);
        const float3 location = rot * float3(coordinates[atomIndex]) + position;
        energy += evalGridAtomEnergyOnly(maps, params, location, mapIndex);
    }

    return energy;
}

// Fused energy + DoF gradient evaluator with zero per-atom gradient array.
// Rigid translation/rotation gradients come purely from grid forces (internal
// central forces cancel identically); torsion derivatives accumulate on the fly
// via the scalar triple product identity:
//   dot(F, cross(axis, c - p)) = dot(axis, cross(c, F)) + dot(F, cross(p, axis))
inline float scoreAndGradient(
    device const float* maps,
    constant AtomData* atoms,
    thread const packed_float3* coordinates,
    thread const float3* torsionAxis,
    thread const float3* torsionMoment,
    constant PairData* pairs,
    float3 position,
    float4 orientation,
    constant GridParams& params,
    constant SearchParams& search,
    thread float* dofGradient
) {
    const uint torsionCount = search.torsionCount;
    for (uint t = 0; t < torsionCount; ++t) {
        dofGradient[6u + t] = 0.0f;
    }

    float energy = 0.0f;

    // 1. Intramolecular pair energies and direct torsion derivative accumulation.
    for (uint index = 0; index < search.pairCount; ++index) {
        const PairData pair = pairs[index];
        const float3 ca = float3(coordinates[pair.a]);
        const float3 delta = ca - float3(coordinates[pair.b]);
        const float r2 = dot(delta, delta);
        if (r2 >= 64.0f || r2 < 1e-12f) continue;

        const float invDist = rsqrt(r2);
        const float d = r2 * invDist - pair.optimalDistance;
        const float g1 = d * 2.0f;
        const float g2 = (d - 3.0f) * 0.5f;
        const float gauss1 = exp(-(g1 * g1));
        const float gauss2 = exp(-(g2 * g2));
        const float rep = min(d, 0.0f);

        float pairEnergy = -0.035579f * gauss1 - 0.005156f * gauss2 + 0.840245f * (rep * rep);
        float derivative = (0.284632f * d) * gauss1 + (0.005156f * g2) * gauss2 + 1.680490f * rep;
        if ((pair.flags & 1u) != 0u) {
            pairEnergy -= 0.035069f * clamp(1.5f - d, 0.0f, 1.0f);
            if (d > 0.5f && d < 1.5f) {
                derivative += 0.035069f;
            }
        }
        if ((pair.flags & 2u) != 0u) {
            pairEnergy -= 0.587439f * clamp(d * (-1.0f / 0.7f), 0.0f, 1.0f);
            if (d > -0.7f && d < 0.0f) {
                derivative += 0.83919857f;
            }
        }
        if (pairEnergy > 0.0f) {
            const float curl = params.curlV / (params.curlV + pairEnergy);
            pairEnergy *= curl;
            derivative *= curl * curl;
        }
        energy += pairEnergy;

        const uint posMask = (pair.flags >> 8u) & 0xffu;
        const uint negMask = (pair.flags >> 16u) & 0xffu;
        if ((posMask | negMask) != 0u) {
            const float3 force = (derivative * invDist) * delta;
            const float3 tau = cross(ca, force);
            uint m = posMask;
            while (m != 0u) {
                const uint t = ctz(m);
                m &= m - 1u;
                dofGradient[6u + t] += dot(torsionAxis[t], tau) + dot(force, torsionMoment[t]);
            }
            m = negMask;
            while (m != 0u) {
                const uint t = ctz(m);
                m &= m - 1u;
                dofGradient[6u + t] -= dot(torsionAxis[t], tau) + dot(force, torsionMoment[t]);
            }
        }
    }

    // 2. Affinity grid energies, rigid force/torque, and torsion derivatives on the fly.
    // Build rotation matrix here so it isn't live across the pair loop.
    const float3x3 rot = quaternionToMatrix(orientation);
    float3 rigidForce = 0.0f;
    float3 rigidTorque = 0.0f;

    for (uint atomIndex = 0; atomIndex < params.atomCount; ++atomIndex) {
        const uint meta = atoms[atomIndex].packedMeta;
        const uint mapIndex = min(meta & 0xffu, params.mapCount - 1u);
        const float3 localPos = float3(coordinates[atomIndex]);
        const float3 relative = rot * localPos;
        const float3 location = relative + position;

        float3 gridForce;
        energy += evalGridAtom(maps, params, location, mapIndex, gridForce);
        rigidForce += gridForce;
        rigidTorque += cross(relative, gridForce);

        uint tMask = (meta >> 8u) & 0xffu;
        if (tMask != 0u) {
            // Row-vector * column-major R computes R^T * gridForce (world -> local).
            const float3 localForce = gridForce * rot;
            const float3 localTau = cross(localPos, localForce);
            while (tMask != 0u) {
                const uint t = ctz(tMask);
                tMask &= tMask - 1u;
                dofGradient[6u + t] += dot(torsionAxis[t], localTau) + dot(localForce, torsionMoment[t]);
            }
        }
    }

    dofGradient[0] = rigidForce.x;
    dofGradient[1] = rigidForce.y;
    dofGradient[2] = rigidForce.z;
    dofGradient[3] = rigidTorque.x;
    dofGradient[4] = rigidTorque.y;
    dofGradient[5] = rigidTorque.z;
    return energy;
}

inline void applyDofStep(
    float3 position,
    float4 orientation,
    thread const float* angles,
    thread const float* step,
    uint torsionCount,
    thread float3& resultPosition,
    thread float4& resultOrientation,
    thread float* resultAngles
) {
    resultPosition = position + float3(step[0], step[1], step[2]);
    const float3 rotation = float3(step[3], step[4], step[5]);
    const float rotLenSq = dot(rotation, rotation);
    resultOrientation = orientation;
    if (rotLenSq > 1e-16f) {
        const float invLen = rsqrt(rotLenSq);
        const float halfAngle = 0.5f * (rotLenSq * invLen);
        float c;
        const float s = sincos(halfAngle, c);
        resultOrientation = normalize(quaternionMultiply(float4(rotation * (invLen * s), c), orientation));
    }
    for (uint i = 0; i < RD_MAX_TORSIONS; ++i) {
        resultAngles[i] = angles[i] + (i < torsionCount ? step[6u + i] : 0.0f);
    }
}

inline void symMatVec(
    thread const float* h,
    thread const float* v,
    uint n,
    thread float* out,
    bool negate
) {
    for (uint row = 0; row < n; ++row) {
        const uint rowBase = row * (row + 1u) / 2u;
        float acc = 0.0f;
        for (uint col = 0; col <= row; ++col) {
            acc = fma(h[rowBase + col], v[col], acc);
        }
        for (uint col = row + 1u; col < n; ++col) {
            acc = fma(h[col * (col + 1u) / 2u + row], v[col], acc);
        }
        out[row] = negate ? -acc : acc;
    }
}

inline float bfgsRefine(
    device const float* maps,
    constant AtomData* atoms,
    constant TorsionData* torsions,
    constant PairData* pairs,
    constant GridParams& grid,
    constant SearchParams& search,
    thread packed_float3* coordinates,
    thread float3& position,
    thread float4& orientation,
    thread float* angles
) {
    const uint n = 6u + search.torsionCount;
    float inverseHessian[RD_HESSIAN_SIZE];
    float gradient[RD_MAX_DOF], nextGradient[RD_MAX_DOF], direction[RD_MAX_DOF];
    float stepVector[RD_MAX_DOF], y[RD_MAX_DOF], hy[RD_MAX_DOF];

    for (uint row = 0; row < n; ++row) {
        const uint rowBase = row * (row + 1u) / 2u;
        for (uint col = 0; col < row; ++col) {
            inverseHessian[rowBase + col] = 0.0f;
        }
        inverseHessian[rowBase + row] = 1.0f;
    }

    const float3 originalPosition = position;
    const float4 originalOrientation = orientation;
    float originalAngles[RD_MAX_TORSIONS];
    for (uint i = 0; i < RD_MAX_TORSIONS; ++i) originalAngles[i] = angles[i];

    float3 torsionAxis[RD_MAX_TORSIONS];
    float3 torsionMoment[RD_MAX_TORSIONS];
    buildFlexibleCoordinates(
        atoms, torsions, angles, grid.atomCount, search.torsionCount,
        coordinates, torsionAxis, torsionMoment
    );
    float energy = scoreAndGradient(
        maps, atoms, coordinates, torsionAxis, torsionMoment, pairs,
        position, orientation, grid, search, gradient
    );
    const float originalEnergy = energy;

    for (uint iteration = 0; iteration < search.localSteps; ++iteration) {
        float gradientNorm = 0.0f;
        for (uint i = 0; i < n; ++i) gradientNorm = fma(gradient[i], gradient[i], gradientNorm);
        if (gradientNorm < 1e-8f) break;

        symMatVec(inverseHessian, gradient, n, direction, true);

        float directionGradient = 0.0f;
        for (uint i = 0; i < n; ++i) directionGradient = fma(direction[i], gradient[i], directionGradient);

        float3 trialPosition = position;
        float4 trialOrientation = orientation;
        float trialAngles[RD_MAX_TORSIONS];
        float trialEnergy = energy;
        float alpha = 1.0f;

        for (uint lineSearch = 0; lineSearch < 10; ++lineSearch) {
            for (uint i = 0; i < n; ++i) stepVector[i] = direction[i] * alpha;
            applyDofStep(
                position, orientation, angles, stepVector, search.torsionCount,
                trialPosition, trialOrientation, trialAngles
            );
            buildFlexibleCoordinates(
                atoms, torsions, trialAngles, grid.atomCount, search.torsionCount,
                coordinates, torsionAxis, torsionMoment
            );
            trialEnergy = scoreAndGradient(
                maps, atoms, coordinates, torsionAxis, torsionMoment, pairs,
                trialPosition, trialOrientation, grid, search, nextGradient
            );
            if (trialEnergy - energy < 0.0001f * alpha * directionGradient) break;
            alpha *= 0.5f;
        }

        float ys = 0.0f;
        for (uint i = 0; i < n; ++i) {
            y[i] = nextGradient[i] - gradient[i];
            ys = fma(y[i], stepVector[i], ys);
        }

        if (iteration == 0u) {
            float yy = 0.0f;
            for (uint i = 0; i < n; ++i) yy = fma(y[i], y[i], yy);
            if (abs(yy) > 1e-7f) {
                const float diagonal = ys / yy;
                for (uint row = 0; row < n; ++row) {
                    const uint rowBase = row * (row + 1u) / 2u;
                    for (uint col = 0; col < row; ++col) {
                        inverseHessian[rowBase + col] = 0.0f;
                    }
                    inverseHessian[rowBase + row] = diagonal;
                }
            }
        }

        if (ys > 1e-7f) {
            symMatVec(inverseHessian, y, n, hy, false);
            float yHy = 0.0f;
            for (uint i = 0; i < n; ++i) yHy = fma(y[i], hy[i], yHy);
            const float invYs = 1.0f / ys;
            const float factor = (1.0f + yHy * invYs) * invYs;
            for (uint row = 0; row < n; ++row) {
                const float sr = stepVector[row];
                const float hr = hy[row];
                const uint rowBase = row * (row + 1u) / 2u;
                for (uint col = 0; col <= row; ++col) {
                    inverseHessian[rowBase + col] +=
                        factor * sr * stepVector[col] - (sr * hy[col] + hr * stepVector[col]) * invYs;
                }
            }
        } else {
            for (uint row = 0; row < n; ++row) {
                const uint rowBase = row * (row + 1u) / 2u;
                for (uint col = 0; col < row; ++col) {
                    inverseHessian[rowBase + col] = 0.0f;
                }
                inverseHessian[rowBase + row] = 1.0f;
            }
        }

        position = trialPosition;
        orientation = trialOrientation;
        energy = trialEnergy;
        for (uint i = 0; i < RD_MAX_TORSIONS; ++i) angles[i] = trialAngles[i];
        for (uint i = 0; i < n; ++i) gradient[i] = nextGradient[i];
    }

    if (energy > originalEnergy) {
        position = originalPosition;
        orientation = originalOrientation;
        for (uint i = 0; i < RD_MAX_TORSIONS; ++i) angles[i] = originalAngles[i];
        energy = originalEnergy;
    }
    return energy;
}

// Single-pose energy + DoF gradient verification kernel (used by unit tests).
kernel void evalPoseGradient(
    device const float* maps [[buffer(0)]],
    constant AtomData* atoms [[buffer(1)]],
    constant TorsionData* torsions [[buffer(2)]],
    constant PairData* pairs [[buffer(3)]],
    constant GridParams& grid [[buffer(4)]],
    constant SearchParams& search [[buffer(5)]],
    device const float* poseIn [[buffer(6)]],   // [pos.xyz, quat.xyzw, angles[0..8]] (15 floats)
    device float* gradOut [[buffer(7)]],        // [energy, dofGradient[0..14]] (15 floats)
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u || grid.atomCount > RD_MAX_ATOMS || search.torsionCount > RD_MAX_TORSIONS) return;
    const float3 position = float3(poseIn[0], poseIn[1], poseIn[2]);
    const float4 orientation = normalize(float4(poseIn[3], poseIn[4], poseIn[5], poseIn[6]));
    float angles[RD_MAX_TORSIONS];
    for (uint i = 0; i < RD_MAX_TORSIONS; ++i) angles[i] = poseIn[7u + i];
    packed_float3 coordinates[RD_MAX_ATOMS];
    float3 torsionAxis[RD_MAX_TORSIONS];
    float3 torsionMoment[RD_MAX_TORSIONS];
    buildFlexibleCoordinates(
        atoms, torsions, angles, grid.atomCount, search.torsionCount,
        coordinates, torsionAxis, torsionMoment
    );
    float dofGradient[RD_MAX_DOF];
    for (uint i = 0; i < RD_MAX_DOF; ++i) dofGradient[i] = 0.0f;
    const float energy = scoreAndGradient(
        maps, atoms, coordinates, torsionAxis, torsionMoment, pairs,
        position, orientation, grid, search, dofGradient
    );
    gradOut[0] = energy;
    for (uint i = 0; i < RD_MAX_DOF; ++i) gradOut[1u + i] = dofGradient[i];
}

template <uint MAX_ATOMS>
inline void flexibleDockImpl(
    device const float* maps,
    constant AtomData* atoms,
    device packed_float4* resultPoses,
    device packed_float4* resultOrientations,
    constant GridParams& grid,
    constant SearchParams& search,
    constant TorsionData* torsions,
    constant PairData* pairs,
    device packed_float4* resultAngles,
    uint lane
) {
    if (lane >= search.lanes || grid.atomCount > MAX_ATOMS || search.torsionCount > RD_MAX_TORSIONS) return;

    uint rng = search.seed ^ (lane * 747796405u + 2891336453u);
    float3 position = float3(search.centerX, search.centerY, search.centerZ)
        + (float3(randomUnit(rng), randomUnit(rng), randomUnit(rng)) - 0.5f)
        * float3(search.spanX, search.spanY, search.spanZ);
    float4 orientation = normalize(float4(
        randomNormal(rng), randomNormal(rng), randomNormal(rng), randomNormal(rng)
    ));
    float angles[RD_MAX_TORSIONS];
    for (uint i = 0; i < RD_MAX_TORSIONS; ++i) {
        angles[i] = i < search.torsionCount ? (randomUnit(rng) * 2.0f - 1.0f) * M_PI_F : 0.0f;
    }

    packed_float3 coordinates[MAX_ATOMS];
    float3 initAxis[RD_MAX_TORSIONS];
    float3 initMoment[RD_MAX_TORSIONS];
    buildFlexibleCoordinates(
        atoms, torsions, angles, grid.atomCount, search.torsionCount,
        coordinates, initAxis, initMoment
    );
    float energy = scoreFlexibleEnergyOnly(maps, atoms, coordinates, pairs, position, orientation, grid, search);

    float bestEnergy = energy;
    float3 bestPosition = position;
    float4 bestOrientation = orientation;
    float bestAngles[RD_MAX_TORSIONS];
    for (uint i = 0; i < RD_MAX_TORSIONS; ++i) bestAngles[i] = angles[i];

    const uint mutationChoices = 2u + search.torsionCount;
    const float invTemperature = 1.0f / search.temperature;

    for (uint step = 0; step < search.steps; ++step) {
        float3 candidatePosition = position;
        float4 candidateOrientation = orientation;
        float candidateAngles[RD_MAX_TORSIONS];
        for (uint i = 0; i < RD_MAX_TORSIONS; ++i) candidateAngles[i] = angles[i];

        const uint changed = randomUInt(rng) % mutationChoices;
        if (changed == 0u) {
            candidatePosition += search.translationMutation * randomInsideSphere(rng);
        } else if (changed == 1u) {
            const float3 rotation = search.rotationMutation * randomInsideSphere(rng);
            const float rotLenSq = dot(rotation, rotation);
            if (rotLenSq > 1e-16f) {
                const float invLen = rsqrt(rotLenSq);
                const float halfAngle = 0.5f * (rotLenSq * invLen);
                float c;
                const float s = sincos(halfAngle, c);
                candidateOrientation = normalize(
                    quaternionMultiply(float4(rotation * (invLen * s), c), orientation)
                );
            }
        } else {
            candidateAngles[changed - 2u] = (randomUnit(rng) * 2.0f - 1.0f) * M_PI_F;
        }

        const float candidateEnergy = bfgsRefine(
            maps, atoms, torsions, pairs, grid, search,
            coordinates, candidatePosition, candidateOrientation, candidateAngles
        );
        const bool accept = step == 0u
            || candidateEnergy < energy
            || randomUnit(rng) < exp((energy - candidateEnergy) * invTemperature);
        if (accept) {
            position = candidatePosition;
            orientation = candidateOrientation;
            energy = candidateEnergy;
            for (uint i = 0; i < RD_MAX_TORSIONS; ++i) angles[i] = candidateAngles[i];
            if (energy < bestEnergy) {
                bestEnergy = energy;
                bestPosition = position;
                bestOrientation = orientation;
                for (uint i = 0; i < RD_MAX_TORSIONS; ++i) bestAngles[i] = angles[i];
            }
        }
    }

    resultPoses[lane] = packed_float4(bestPosition, bestEnergy);
    resultOrientations[lane] = packed_float4(bestOrientation);
    resultAngles[lane * 2u] = packed_float4(bestAngles[0], bestAngles[1], bestAngles[2], bestAngles[3]);
    resultAngles[lane * 2u + 1u] = packed_float4(bestAngles[4], bestAngles[5], bestAngles[6], bestAngles[7]);
}

kernel void flexibleDock24(
    device const float* maps [[buffer(0)]],
    constant AtomData* atoms [[buffer(1)]],
    device packed_float4* resultPoses [[buffer(2)]],
    device packed_float4* resultOrientations [[buffer(3)]],
    constant GridParams& grid [[buffer(4)]],
    constant SearchParams& search [[buffer(5)]],
    constant TorsionData* torsions [[buffer(6)]],
    constant PairData* pairs [[buffer(7)]],
    device packed_float4* resultAngles [[buffer(8)]],
    uint lane [[thread_position_in_grid]]
) {
    flexibleDockImpl<24u>(maps, atoms, resultPoses, resultOrientations, grid, search, torsions, pairs, resultAngles, lane);
}

kernel void flexibleDock40(
    device const float* maps [[buffer(0)]],
    constant AtomData* atoms [[buffer(1)]],
    device packed_float4* resultPoses [[buffer(2)]],
    device packed_float4* resultOrientations [[buffer(3)]],
    constant GridParams& grid [[buffer(4)]],
    constant SearchParams& search [[buffer(5)]],
    constant TorsionData* torsions [[buffer(6)]],
    constant PairData* pairs [[buffer(7)]],
    device packed_float4* resultAngles [[buffer(8)]],
    uint lane [[thread_position_in_grid]]
) {
    flexibleDockImpl<40u>(maps, atoms, resultPoses, resultOrientations, grid, search, torsions, pairs, resultAngles, lane);
}

kernel void flexibleDock(
    device const float* maps [[buffer(0)]],
    constant AtomData* atoms [[buffer(1)]],
    device packed_float4* resultPoses [[buffer(2)]],
    device packed_float4* resultOrientations [[buffer(3)]],
    constant GridParams& grid [[buffer(4)]],
    constant SearchParams& search [[buffer(5)]],
    constant TorsionData* torsions [[buffer(6)]],
    constant PairData* pairs [[buffer(7)]],
    device packed_float4* resultAngles [[buffer(8)]],
    uint lane [[thread_position_in_grid]]
) {
    flexibleDockImpl<RD_MAX_ATOMS>(maps, atoms, resultPoses, resultOrientations, grid, search, torsions, pairs, resultAngles, lane);
}
