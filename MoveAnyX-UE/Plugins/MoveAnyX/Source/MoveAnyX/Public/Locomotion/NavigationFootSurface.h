// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.
#pragma once

#include "HumanoidRig.h"

class USkeletalMesh;
struct FPoseContext;

namespace NavigationFootLock
{
using FSoleSample = HumanoidRig::FSoleSample;

MOVEANYX_API TArray<FSoleSample> BuildSoleSamples(const USkeletalMesh& Mesh, FName FootRoot);
}
