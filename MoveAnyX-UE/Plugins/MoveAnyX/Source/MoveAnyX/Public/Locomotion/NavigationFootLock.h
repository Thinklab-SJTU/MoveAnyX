// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"

namespace NavigationFootLock
{
inline FTransform SampleSequenceBoneComponent(const UAnimSequence* Sequence, FName Bone, double Time)
{
	if (!IsValid(Sequence) || !IsValid(Sequence->GetSkeleton())) return FTransform::Identity;
	const FReferenceSkeleton& Skeleton = Sequence->GetSkeleton()->GetReferenceSkeleton();
	FTransform Component = FTransform::Identity;
	for (int32 Index = Skeleton.FindBoneIndex(Bone); Index != INDEX_NONE; Index = Skeleton.GetParentIndex(Index))
	{
		FTransform Local;
		Sequence->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Index), FAnimExtractContext(Time, false), true);
		Component *= Local;
	}
	return Component;
}

/** Carry the actual parent with its solved ancestor, preserving intermediate joints. */
inline FTransform SolvedLocalTransform(
	const FTransform& SolvedBone, const FTransform& AuthoredParent,
	const FTransform& AuthoredAncestor, const FTransform& SolvedAncestor)
{
	const FTransform SolvedParent =
		AuthoredParent.GetRelativeTransform(AuthoredAncestor) * SolvedAncestor;
	return SolvedBone.GetRelativeTransform(SolvedParent);
}
}
