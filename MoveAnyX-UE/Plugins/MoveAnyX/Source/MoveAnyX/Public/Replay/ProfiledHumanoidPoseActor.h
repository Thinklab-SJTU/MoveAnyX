// Copyright (c) 2026 MoveAnyX. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ProfiledHumanoidPoseActor.generated.h"

class UPoseableMeshComponent;
class USkeletalMeshComponent;

/** Applies a humanoid pose in the bound asset's parent-local bone space. */
UCLASS()
class MOVEANYX_API AProfiledHumanoidPoseActor : public AActor
{
    GENERATED_BODY()

public:
    AProfiledHumanoidPoseActor();

    UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Pose")
    bool BindSkeleton(USkeletalMeshComponent* Reference, const TArray<FName>& BoneNames);

    UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Pose")
    bool ApplyPose(const FTransform& MeshTransform, const TArray<FTransform>& LocalBones);

    UFUNCTION(BlueprintPure, Category = "WalkAnywhere|Pose")
    UPoseableMeshComponent* GetPoseMesh() const { return PoseMesh; }

    /** Dominant-link surface samples in mesh bind space, centimetres, for contact fitting. */
    UFUNCTION(BlueprintPure, Category = "WalkAnywhere|Pose")
    FString GetBindSurfaceSamples() const;

    /** Surface samples with an extra anatomical region field for palm fitting. */
    UFUNCTION(BlueprintPure, Category = "WalkAnywhere|Pose")
    FString GetBindAnatomicalSurfaceSamples(const TArray<FName>& WristNames) const;

    /** Anatomically signed finger and palm axes in the mesh bind frame. */
    UFUNCTION(BlueprintPure, Category = "WalkAnywhere|Pose")
    FString GetBindPalmAxes(const TArray<FName>& WristNames) const;

    UFUNCTION(BlueprintPure, Category = "WalkAnywhere|Pose")
    FString GetLastPoseError() const { return LastError; }

private:
    FString ReadBindSurfaceSamples(const TArray<FName>* WristNames) const;
    bool Fail(const TCHAR* Message);

    UPROPERTY()
    TObjectPtr<UPoseableMeshComponent> PoseMesh;

    TArray<int32> BoneIndices;
    FString LastError;
};
