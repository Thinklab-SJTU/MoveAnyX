// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.
#include "NavigationFootSurface.h"

TArray<NavigationFootLock::FSoleSample> NavigationFootLock::BuildSoleSamples(
    const USkeletalMesh& Mesh, FName FootRoot)
{
    return HumanoidRig::BuildSkinSamples(Mesh, FootRoot);
}
