#pragma once
#include "CoreMinimal.h"
#include "BoneControllers/AnimNode_SkeletalControlBase.h"
#include "AnimNode_EgoTerrainFeet.h"
#include "EgoVaultTypes.h"
#include "AnimNode_EgoHandContact.generated.h"

/** World contact targets copied on the game thread; no UObject access during solve. */
USTRUCT(BlueprintInternalUseOnly)
struct MOVEANYX_API FAnimNode_EgoHandContact : public FAnimNode_SkeletalControlBase
{
    GENERATED_BODY()
    FAnimNode_EgoHandContact();
    UPROPERTY(EditAnywhere, Category="Rig") FEgoLimbBones Left;
    UPROPERTY(EditAnywhere, Category="Rig") FEgoLimbBones Right;
    virtual bool HasPreUpdate() const override { return true; }
    virtual void PreUpdate(const UAnimInstance* InAnimInstance) override;
    virtual void InitializeBoneReferences(const FBoneContainer& RequiredBones) override;
    virtual bool IsValidToEvaluate(const USkeleton* Skeleton, const FBoneContainer& RequiredBones) override;
    virtual void EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output, TArray<FBoneTransform>& Out) override;
private:
    FEgoHandIKTarget Targets[2];
    FTransform Component = FTransform::Identity;
    FName LeanBone = NAME_None;
    FQuat WorldLean = FQuat::Identity;
};
