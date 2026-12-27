#pragma once

#include "Animation/AnimInstance.h"
#include "EgoTerrainAnimInstance.generated.h"

/** Carries the native locomotion executor's pose goals into the terrain graph. */
UCLASS(Transient, Blueprintable)
class MOVEANYX_API UEgoTerrainAnimInstance : public UAnimInstance
{
    GENERATED_BODY()

public:
    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    int32 LocomotionMode = 0;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    bool bWorldFootTargets = false;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    bool EnableFootIK = false;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    float FootIKAlpha = 0.0f;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    FVector PelvisIKOffset = FVector::ZeroVector;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    FVector LeftAnkleIKOffset = FVector::ZeroVector;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    FVector RightAnkleIKOffset = FVector::ZeroVector;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    float LeftFootIKAlpha = 0.0f;

    UPROPERTY(Transient, BlueprintReadOnly, Category="Terrain")
    float RightFootIKAlpha = 0.0f;
};
