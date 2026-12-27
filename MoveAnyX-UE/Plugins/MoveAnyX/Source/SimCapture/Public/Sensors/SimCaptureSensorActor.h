// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "CaptureManager.h" // FFrameCaptureData definition
#include "SimCaptureSensorActor.generated.h"

class UTextureRenderTarget2D;
class UPrimitiveComponent;
class USceneCaptureComponent2D;
struct FFrameCaptureData;

UCLASS(Abstract, BlueprintType)
class SIMCAPTURE_API ASimCaptureSensorActor : public AActor
{
	GENERATED_BODY()

public:
	ASimCaptureSensorActor();

	// -- Config ---------------------------------------------------------

	UPROPERTY(EditAnywhere, Category = "SimCapture|Sensor")
	int32 CaptureWidth = 640;

	UPROPERTY(EditAnywhere, Category = "SimCapture|Sensor")
	int32 CaptureHeight = 480;

	UPROPERTY(EditAnywhere, Category = "SimCapture|Sensor")
	float FOV = 90.0f;

	/** Offset relative to the ego (in ego's local frame). fp/head default. */
	UPROPERTY(EditAnywhere, Category = "SimCapture|Sensor")
	FTransform RelativeOffset = FTransform::Identity;

	/** Output-subtree label, e.g. "rgb_fp" / "rgb_tp". Decides the on-disk dir. */
	UPROPERTY(EditAnywhere, Category = "SimCapture|Sensor")
	FString SensorLabel = TEXT("rgb");

	// -- Lifecycle --------------------------------------------------------

	/** Create render target + capture component (subclass configures source). */
	virtual void InitializeSensor();

	/** Called every tick by CaptureManager. Default: no-op. */
	virtual void CaptureFrame(FFrameCaptureData& OutData) {}

	/** Set this sensor's world transform from the ego transform + RelativeOffset. */
	void ApplyEgoTransform(const FTransform& EgoWorldTransform);
	/** Exclude annotation sidecar primitives from this sensor's scene capture. */
	void HidePrimitives(const TArray<UPrimitiveComponent*>& Components);


	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

protected:
	UPROPERTY()
	TObjectPtr<UTextureRenderTarget2D> CaptureRenderTarget;

	UPROPERTY()
	TObjectPtr<USceneCaptureComponent2D> CaptureComponent2D;

	/** Subclass: configure CaptureSource / showflags / material. */
	virtual void ConfigureCaptureComponent();

	/** Pixel format for the render target (RGB: BGRA8; Depth: float). */
	virtual EPixelFormat GetRenderTargetFormat() const { return PF_B8G8R8A8; }

	/** Whether the render target uses linear gamma (depth needs linear). */
	virtual bool GetUseLinearGamma() const { return false; }

	/** Create the render target at CaptureWidth x CaptureHeight. */
	void CreateRenderTarget();
};
