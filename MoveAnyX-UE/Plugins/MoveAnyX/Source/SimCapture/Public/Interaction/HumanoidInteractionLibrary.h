// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "HumanoidInteractionComponent.h"
#include "HumanoidInteractionLibrary.generated.h"

class UAnimSequence;
class AActor;
class USkeletalMeshComponent;

/** Actor-reference interaction API exposed to SPEAR reflection. */
UCLASS()
class SIMCAPTURE_API UHumanoidInteractionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	static UAnimSequence* ResolveInteractionClip(AActor* Humanoid, const FString& ClipOrAction, FString& Error);
	UFUNCTION(BlueprintPure, Category = "Humanoid|Interaction")
	static FName ResolveHumanoidBone(const USkeletalMeshComponent* Mesh, FName Role);

	UFUNCTION(BlueprintPure, Category = "Humanoid|Interaction")
	static FPushApproachResult ComputePushApproach(
		AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputePullApproach(
		AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputeCarryApproach(
		AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputeKickApproach(
		AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputeBoxingApproach(
		AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputePressButtonApproach(
		AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Interaction")
	static FHumanoidInteractionStatus PreparePush(
		AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm = 8.0f);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Interaction")
	static FHumanoidInteractionStatus StartPush(
		AActor* Humanoid, AActor* Target, const FPushInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus PreparePull(
		AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartPull(
		AActor* Humanoid, AActor* Target, const FPullInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus PrepareCarry(
		AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartCarry(
		AActor* Humanoid, AActor* Target, const FCarryInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus PrepareKick(
		AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm = 5.0f);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartKick(
		AActor* Humanoid, AActor* Target, const FKickInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus PrepareBoxing(
		AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm = 5.0f);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartBoxing(
		AActor* Humanoid, AActor* Target, const FBoxingInteractionSpec& Spec);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus PreparePressButton(
		AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec,
		FVector ApproachLocation, float AcceptanceRadiusCm = 5.0f);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartPressButton(
		AActor* Humanoid, AActor* Target, const FPressButtonInteractionSpec& Spec);

	/** Plan the planted contact stance from the selected clip and the actual arm. */
	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FPushApproachResult ComputeDoorApproach(AActor* Humanoid, AActor* Door,
		bool bBackSide, bool bPullDoor, bool bUseHandle, float StanceNormalDistanceCm);

	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction")
	static FHumanoidInteractionStatus StartDoorHandleReach(
		AActor* Humanoid, AActor* Door, bool bBackSide, bool bPullDoor = false,
		bool bCloseDoor = false,
		bool bUseHandle = true,
		float OpenAngleDegrees = 95.0f,
		FString CrossingAnimationAsset = TEXT(""),
		float CrossingReferenceSpeedCmPerSecond = 120.0f,
		float CrossingSpeedCmPerSecond = 90.0f,
		float StanceNormalDistanceCm = 35.0f);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Interaction")
	static FHumanoidInteractionStatus StopInteraction(AActor* Humanoid);

	UFUNCTION(BlueprintPure, Category = "Humanoid|Interaction")
	static FHumanoidInteractionStatus GetInteractionStatus(AActor* Humanoid);

private:
	static UHumanoidInteractionComponent* GetOrCreate(AActor* Humanoid);
};
