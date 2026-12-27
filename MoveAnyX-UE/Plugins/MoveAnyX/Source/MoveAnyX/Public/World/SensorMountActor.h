// Copyright (c) 2026 MoveAnyX. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "SensorMountActor.generated.h"

class USkeletalMeshComponent;

/** Performs one-time native skeletal-bone attachment for an external sensor actor. */
UCLASS()
class MOVEANYX_API ASensorMountActor : public AActor
{
	GENERATED_BODY()

public:
	ASensorMountActor();

	UFUNCTION(BlueprintCallable, Category="Walk Anywhere|Sensor")
	bool ConfigureBoneMount(
		AActor* InSensorActor,
		AActor* InTargetActor,
		FName InComponentName,
		FName InBoneName,
		FVector InOffsetLocation,
		FRotator InOffsetRotation,
		bool bInApplySMPLAxisCorrection,
		bool bInUseHeadEyeMidpoint);

private:
	TWeakObjectPtr<AActor> SensorActor;
	TWeakObjectPtr<AActor> TargetActor;
	TWeakObjectPtr<USkeletalMeshComponent> SkeletalMesh;
	FName BoneName;
	FTransform RelativeOffset = FTransform::Identity;
	bool bApplySMPLAxisCorrection = false;
	bool bUseHeadEyeMidpoint = false;

	USkeletalMeshComponent* ResolveSkeletalMesh(AActor* InTargetActor, FName InComponentName) const;
};
