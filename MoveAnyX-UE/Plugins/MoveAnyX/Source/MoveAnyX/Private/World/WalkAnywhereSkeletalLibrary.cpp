#include "WalkAnywhereSkeletalLibrary.h"

#include "Engine/SkeletalMesh.h"

FTransform UWalkAnywhereSkeletalLibrary::GetReferenceBoneTransform(
    const USkeletalMesh* SkeletalMesh, const FName BoneName)
{
    if (!SkeletalMesh)
    {
        return FTransform::Identity;
    }
    const FReferenceSkeleton& Skeleton = SkeletalMesh->GetRefSkeleton();
    const int32 Index = Skeleton.FindBoneIndex(BoneName);
    return Index == INDEX_NONE ? FTransform::Identity : Skeleton.GetRefBonePose()[Index];
}
