// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Delegates/DelegateCombinations.h"
#include "GameFramework/Actor.h"
#include "WalkAnywhereTaskActors.generated.h"

class USceneComponent;
class UStaticMeshComponent;
class UPointLightComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE(FWalkAnywhereButtonPressed);

UCLASS(BlueprintType)
class SIMCAPTURE_API AWalkAnywhereHingedDoor : public AActor
{
	GENERATED_BODY()
public:
	AWalkAnywhereHingedDoor();
	virtual void Tick(float DeltaSeconds) override;
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Door") bool StartOpening(float OpenAngleDegrees = 95.0f);
	/** Drive the lever explicitly during a humanoid interaction. */
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Door") void SetHandlePressAlpha(float Alpha);
	/** Drive the leaf explicitly while the hand remains on the moving handle. */
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Door") void SetOpenAngleDegrees(float AngleDegrees);
	/** Once the leaf has visibly cleared the aperture, allow the capsule through it. */
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Door") void SetLeafBlocksPawn(bool bBlocksPawn);
	/** Show a lever on both faces. Handle-less push interactions hide both. */
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Door") void SetHandlesVisible(bool bVisible);
	/** Whether this leaf exposes the operable handle, strike plate, and latch bolt. */
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") bool AreHandlesVisible() const { return bHandlesVisible; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetHingeWorldLocation() const;
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetHandleWorldLocation(bool bBackSide = false) const;
	/** Hand/finger up direction after the lever has rotated. */
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetHandleFingerDirectionWorld(bool bBackSide = false) const;
	/** Flat-palm contact point near the latch edge for a handle-less push. */
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetPushContactWorldLocation(bool bBackSide = false) const;
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetLeafForwardVector() const;
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") FVector GetDoorwayWorldLocation(float SignedNormalDistanceCm = 0.0f) const;
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") bool IsOpen() const { return bOpen; }
	/** Magnitude exposed to task code; CurrentAngle remains signed internally. */
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") float GetOpenAngleDegrees() const { return FMath::Abs(CurrentAngle); }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") float GetSignedOpenAngleDegrees() const { return CurrentAngle; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") float GetHandlePressAlpha() const { return HandlePressAlpha; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") float GetHandleAngleDegrees() const { return 28.0f * HandlePressAlpha; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") bool IsLatchReleased() const { return bLatchReleased || !bHandlesVisible; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Door") float GetOpenFraction() const { return FMath::Clamp(FMath::Abs(CurrentAngle) / FMath::Max(FMath::Abs(TargetAngle), 1.0f), 0.0f, 1.0f); }
private:
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> SceneRoot;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> Hinge;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> LeftJamb;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> RightJamb;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> Header;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> Leaf;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> HandlePivot;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> HandlePlate;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> HandleKnob;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> HandleLever;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> HandleGrip;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> BackHandlePivot;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> BackHandlePlate;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> BackHandleKnob;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> BackHandleLever;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> BackHandleGrip;
	/** The visible locking hardware is separate from the lever so a press has
	 * an inspectable mechanical consequence: the bolt retracts from the strike. */
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> LatchBolt;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> LatchStrike;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UPointLightComponent> InteractionFillLight;
	float CurrentAngle = 0.0f;
	float HandlePressAlpha = 0.0f;
	float TargetAngle = 95.0f;
	float Elapsed = 0.0f;
	bool bOpening = false;
	bool bOpen = false;
	bool bLatchReleased = false;
	bool bHandlesVisible = true;
};

/** A visible, stateful task button driven by PressButtonInteraction. */
UCLASS(BlueprintType)
class SIMCAPTURE_API AWalkAnywhereButton : public AActor
{
	GENERATED_BODY()
public:
	AWalkAnywhereButton();

	/** Set the normalized mechanical depression. Rising through the trigger point fires once. */
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Button") void SetPressAlpha(float Alpha);
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") FVector GetContactWorldLocation() const;
	/** Direction in which the hand moves while depressing the button. */
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") FVector GetPressDirectionWorld() const;
	float GetFaceRadiusCm() const;
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") float GetPressAlpha() const { return PressAlpha; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") float GetPressTravelCm() const { return PressTravelCm; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") int32 GetPressCount() const { return PressCount; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Button") bool IsPressed() const { return bPressed; }

	UPROPERTY(BlueprintAssignable, Category="WalkAnywhere|Button")
	FWalkAnywhereButtonPressed OnPressed;

private:
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> SceneRoot;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> Housing;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> Plunger;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> ContactPoint;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UPointLightComponent> IndicatorLight;
	UPROPERTY(EditAnywhere, Category="WalkAnywhere|Button") float PressTravelCm = 3.0f;
	UPROPERTY(EditAnywhere, Category="WalkAnywhere|Button") float TriggerAlpha = 0.82f;
	float PressAlpha = 0.0f;
	int32 PressCount = 0;
	bool bPressed = false;
	FVector PlungerRestLocation = FVector::ZeroVector;
	/** Half-depth of the visible plunger cube along local X. */
	float PlungerHalfDepthCm = 3.0f;
};

UCLASS(BlueprintType)
class SIMCAPTURE_API AWalkAnywhereSofa : public AActor
{
	GENERATED_BODY()
public:
	AWalkAnywhereSofa();
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Sofa") float GetSeatSurfaceZ() const { return SeatSurfaceZ; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Sofa") FVector GetSeatSizeCm() const { return SeatSizeCm; }
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Sofa") FVector GetSeatCenterWorld() const { return GetActorTransform().TransformPosition(SeatCenterLocal); }
private:
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneComponent> SceneRoot;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> SeatBase;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> SeatCushion;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> BackBase;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> LeftArm;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UStaticMeshComponent> RightArm;
	UPROPERTY(VisibleAnywhere) TArray<TObjectPtr<UStaticMeshComponent>> Supports;
	UPROPERTY(VisibleAnywhere) float SeatSurfaceZ = 54.0f;
	UPROPERTY(VisibleAnywhere) FVector SeatSizeCm = FVector(80.0f, 150.0f, 18.0f);
	UPROPERTY(VisibleAnywhere) FVector SeatCenterLocal = FVector::ZeroVector;
};
