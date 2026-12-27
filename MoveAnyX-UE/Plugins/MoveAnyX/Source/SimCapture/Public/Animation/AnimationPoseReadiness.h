// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "Animation/AnimSingleNodeInstance.h"
#include "Animation/AnimTypes.h"
#include "Animation/PoseSnapshot.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"

namespace SimCapturePose
{
/** SnapshotPose also succeeds on an unanimated bind pose. That is not a
 * transition source: blending it into the first action exposes initialization.
 * Compare local bone rotations, not world heading, root height or body geometry.
 */
inline bool HasAuthoredArticulation(const FPoseSnapshot& Snapshot, const FReferenceSkeleton& Reference)
{
    if (!Snapshot.bIsValid) return false;
    const TArray<FTransform>& Bind = Reference.GetRefBonePose();
    for (int32 Index = 0; Index < Snapshot.LocalTransforms.Num(); ++Index)
    {
        if (!Snapshot.BoneNames.IsValidIndex(Index)) continue;
        const int32 Bone = Reference.FindBoneIndex(Snapshot.BoneNames[Index]);
        // Root placement alone does not make a reference-pose body animated.
        if (Bone <= 0 || !Bind.IsValidIndex(Bone)) continue;
        if (Snapshot.LocalTransforms[Index].GetRotation().AngularDistance(
                Bind[Bone].GetRotation()) > 1.e-4f) return true;
    }
    return false;
}

inline bool IsSourceReady(bool bHasInstance, bool bHasAsset, float AssetTime,
    float DeltaSeconds, bool bHasUpdated, bool bHasArticulation)
{
    if (!bHasInstance) return bHasArticulation; // Explicitly posed meshes.
    const bool bAdvancedAsset = bHasAsset && AssetTime > KINDA_SMALL_NUMBER && bHasUpdated;
    const bool bAdvancedGraph = DeltaSeconds > KINDA_SMALL_NUMBER && bHasUpdated;
    return (bAdvancedAsset || bAdvancedGraph) && (bHasArticulation || bAdvancedAsset);
}

inline bool CanBlendFromSnapshot(USkeletalMeshComponent* Mesh, const FPoseSnapshot& Snapshot)
{
    if (!Mesh || !Snapshot.bIsValid || !Mesh->GetSkeletalMeshAsset()) return false;
    UAnimInstance* Instance = Mesh->GetAnimInstance();
    UAnimSingleNodeInstance* Node = Mesh->GetSingleNodeInstance();
    const bool bAsset = Node && IsValid(Node->GetCurrentAsset());
    const float Time = Node ? Node->GetCurrentTime() : 0.f;
    const float Delta = Instance ? Instance->GetDeltaSeconds() : 0.f;
    const bool bUpdated = Instance && Instance->GetUpdateCounter().HasEverBeenUpdated();
    const bool bArticulation = HasAuthoredArticulation(Snapshot, Mesh->GetSkeletalMeshAsset()->GetRefSkeleton());
    const bool bReady = IsSourceReady(Instance != nullptr, bAsset, Time, Delta, bUpdated, bArticulation);
    // A default asset can already exist at t=0 immediately after spawning.
    // Asset presence alone therefore does not prove an authored transition source.
    UE_LOG(LogTemp, Display, TEXT("[PoseSource] instance=%s asset=%s time=%.4f delta=%.4f updated=%d articulation=%d ready=%d"),
        *GetNameSafe(Instance), Node ? *GetNameSafe(Node->GetCurrentAsset()) : TEXT("None"),
        Time, Delta, int32(bUpdated), int32(bArticulation), int32(bReady));
    return bReady;
}
}
