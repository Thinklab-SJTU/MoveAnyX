#pragma once
#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "EgoVaultTypes.h"
#include "EgoDropTypes.generated.h"

/** Measured clip capability, independent of scene coordinates and navigation. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoDropAction
{
    GENERATED_BODY()
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) TObjectPtr<UAnimSequence> Animation;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) TObjectPtr<UPoseSearchDatabase> Database;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float TakeoffTime=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float LandingTime=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float Duration=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float ReferenceDrop=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float PreparationDistance=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float FlightDistance=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float LaunchHeight=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float ReleaseTime=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float ReleaseVelocityZ=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float PelvisHeight=0;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FEgoVaultHand SupportHand;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) FVector PalmNormal=FVector::ZeroVector;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxHandCorrection=18.f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) bool GroundSupport=false;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly) float SupportHeight=0;
    UPROPERTY() TArray<FQuat> WristRotations;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MinDropScale=.65f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MaxDropScale=1.4f;
    UPROPERTY() TArray<FEgoVaultPose> Poses;
    UPROPERTY() TArray<FName> Bones;
    UPROPERTY() TArray<float> Radii;
    FEgoVaultPose Sample(float Time) const;
    FQuat WristRotation(float Time) const;
    bool IsValid() const;
};

UCLASS(BlueprintType)
class MOVEANYX_API UEgoDropProfile : public UDataAsset
{
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Drop") FEgoDropAction Action;
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Drop") FEgoDropAction GroundAction;
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FDropAssessment
{
    GENERATED_BODY()
    UPROPERTY(BlueprintReadOnly) bool CanDrop=false;
    UPROPERTY(BlueprintReadOnly) FString Reason;
    UPROPERTY(BlueprintReadOnly) float Height=0;
    UPROPERTY(BlueprintReadOnly) float EdgeDistance=-1;
    UPROPERTY(BlueprintReadOnly) float FlightTime=0;
    UPROPERTY(BlueprintReadOnly) FVector Landing=FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly) FVector SupportPoint=FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly) FName SupportKind;
};
