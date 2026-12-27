#pragma once
#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "EgoVaultTypes.generated.h"

class UAnimSequence;
class UPoseSearchDatabase;

/** Sampled in the source skeleton space (Y forward, Z up), recentered in XY. */
USTRUCT()
struct FEgoVaultPose
{
    GENERATED_BODY()
    UPROPERTY() FVector Travel = FVector::ZeroVector;
    UPROPERTY() TArray<FVector> Body;
    UPROPERTY() TArray<FQuat> HandRotations;
};

USTRUCT()
struct FEgoVaultLeg
{
    GENERATED_BODY()
    UPROPERTY() FIntVector Chain = FIntVector(INDEX_NONE);
    UPROPERTY() TArray<int32> FootSamples;
};

struct FEgoVaultFootTarget
{
    FVector Knee = FVector::ZeroVector;
    FVector Ankle = FVector::ZeroVector;
    bool bActive = false;
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoVaultHand
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float Enter = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float Plant = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float Release = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float Exit = 0.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FVector Wrist = FVector::ZeroVector;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FQuat Rotation = FQuat::Identity;
    // Palm center relative to wrist, measured toward the middle-finger knuckle.
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FVector PalmOffset = FVector::ZeroVector;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FVector PalmNormal = FVector::ZeroVector;
    UPROPERTY(EditAnywhere, Category="Collision") TArray<int32> ContactSamples;
    UPROPERTY(EditAnywhere, Category="Collision") TArray<FIntPoint> FingertipSweeps;
    float Weight(float Time) const;
};

/** Capability and contact timing belong to the clip, not a particular obstacle. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoVaultAction
{
    GENERATED_BODY()
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FName Name = TEXT("vault_two_hand");
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) TObjectPtr<UAnimSequence> Animation;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) TObjectPtr<UPoseSearchDatabase> Database;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float Duration = 0.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float ReferenceHeight = 0.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float PelvisHeight = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxHeightAdjustment = 15.f;
    // Downward adaptation is separately bounded and still requires full contact/clearance validation.
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxLowerHeightAdjustment = 32.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MinDistanceScale = .85f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxDistanceScale = 1.15f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxHandCorrection = 18.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) TArray<FEgoVaultHand> Hands;
    UPROPERTY() TArray<FEgoVaultPose> Poses;
    UPROPERTY() TArray<FName> BodyBones;
    UPROPERTY() TArray<float> BodyRadii;
    /** Baked samples use a measured standing sole as their vertical origin. */
    UPROPERTY(EditAnywhere, Category="Collision") bool bGroundReferencedSamples = false;
    // Indices refer to BodyBones and the corresponding points in each sampled pose.
    // Defaults match previously baked vault profiles.
    UPROPERTY(EditAnywhere, Category="Collision") TArray<int32> SoleSamples = {5, 6, 9, 10};
    UPROPERTY() TArray<FEgoVaultLeg> Legs;
    UPROPERTY(EditAnywhere, Category="Collision") TArray<FIntVector> ArmChains = {
        FIntVector(11, 12, 13), FIntVector(14, 15, 16)};
    UPROPERTY(EditAnywhere, Category="Collision") TArray<FIntPoint> BodySweeps = {
        FIntPoint(3, 4), FIntPoint(4, 5), FIntPoint(7, 8), FIntPoint(8, 9),
        FIntPoint(0, 1), FIntPoint(1, 2)};
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxSupportLowering = 8.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float PalmClearance = 1.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float UnplantedHandClearance = 2.4f;
    FEgoVaultAction ToWorldScale(float Scale) const;
    FEgoVaultPose Sample(float Time) const;
    int32 HandForSample(int32 SampleIndex) const;
    TArray<FIntPoint> HandTipSweeps(int32 HandIndex) const;
    float HeightWeight(float Time) const;
    bool IsValid() const;
};

/** Each clip owns its own calibration; selecting one never overwrites another. */
UCLASS(BlueprintType)
class MOVEANYX_API UEgoVaultProfile : public UDataAsset
{
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Vault") TObjectPtr<UAnimSequence> SourceAnimation;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Vault") FEgoVaultAction Action;
    // The full source retains its turn/recovery. The action returns control
    // after the landed turn, before the source's unrelated lateral steps.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Vault") float ActionEndTime = 1.8f;
    // Baking affects only the generated InPlace clip, never the accepted source.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float SupportPlaneHeight = 90.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float LeftPalmThickness = 2.8f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float RightPalmThickness = 3.f;
    // Anatomical palm pads are not exactly parallel to the metacarpal plane.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float LeftPalmRollDegrees = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float RightPalmRollDegrees = 3.f;
    // Keep the thumb pad above the support while flattening the palm. This
    // adjusts only the generated box clip and preserves thumb bone lengths.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float ThumbTipClearance = 2.4f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float HandPreparationLead = .20f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float HandReleaseLift = 12.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float HandRecoveryTime = .15f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float SupportClearance = .15f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float SupportBackwardOffset = 17.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Support") float SupportLeanDegrees = 30.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Clearance") float LeftSwingLift = 30.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Clearance") float RightSwingLift = 25.f;
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FObstacleVaultAssessment
{
    GENERATED_BODY()
    UPROPERTY(BlueprintReadOnly) bool CanVault = false;
    UPROPERTY(BlueprintReadOnly) FString Reason;
    UPROPERTY(BlueprintReadOnly) float Height = 0.f;
    UPROPERTY(BlueprintReadOnly) float Depth = 0.f;
    UPROPERTY(BlueprintReadOnly) float DistanceScale = 1.f;
    UPROPERTY(BlueprintReadOnly) FVector Landing = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly) FVector LeftPalm = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly) FVector RightPalm = FVector::ZeroVector;
};

struct FEgoHandIKTarget
{
    float Weight = 0.f;
    FTransform Wrist = FTransform::Identity;
    // Optional unilateral contact: blending a lowered body must not pull the
    // palm through its support plane. Legacy/drop targets retain their solve.
    bool ConstrainSupportPlane = false;
    float UnplantedClearance = 0.f;
    FVector ResolvePosition(const FVector& Animated) const
    {
        FVector Result=FMath::Lerp(Animated,Wrist.GetLocation(),Weight);
        if(ConstrainSupportPlane)Result.Z=FMath::Max(Result.Z,Wrist.GetLocation().Z+UnplantedClearance*(1.f-Weight));
        return Result;
    }
};
