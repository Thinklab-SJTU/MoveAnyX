// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "SimCaptureSensorActor.h"

#include "Engine/TextureRenderTarget2D.h"
#include "Components/SceneCaptureComponent2D.h"

ASimCaptureSensorActor::ASimCaptureSensorActor()
{
	PrimaryActorTick.bCanEverTick = true;
	// Sync transform / capture after physics so poses are final.
	PrimaryActorTick.TickGroup = TG_PostPhysics;

	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("SensorRoot"));

	// Create the capture component here (constructor) so it gets a proper
	// lifetime: registered with the CDO, spawned with the actor, and attached
	// to the root. Runtime-NewObject scene captures never render correctly.
	CaptureComponent2D = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("CaptureComponent2D"));
	CaptureComponent2D->SetupAttachment(RootComponent);
	CaptureComponent2D->bCaptureEveryFrame = false;
	CaptureComponent2D->bCaptureOnMovement = false;
	// Render on demand without losing view state.
	CaptureComponent2D->bAlwaysPersistRenderingState = true;
	CaptureComponent2D->bHiddenInGame = false;
	CaptureComponent2D->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives;
}

void ASimCaptureSensorActor::CreateRenderTarget()
{
	if (!CaptureRenderTarget)
	{
		CaptureRenderTarget = NewObject<UTextureRenderTarget2D>(this);
	}
	const int32 W = CaptureWidth > 0 ? CaptureWidth : 640;
	const int32 H = CaptureHeight > 0 ? CaptureHeight : 480;
	const bool bLinear = GetUseLinearGamma();
	const EPixelFormat Format = GetRenderTargetFormat();
	CaptureRenderTarget->InitCustomFormat(W, H, Format, bLinear);
	CaptureRenderTarget->UpdateResource();
}

void ASimCaptureSensorActor::InitializeSensor()
{
	// Ensure the capture component is registered even under SpawnActorDeferred.
	if (!CaptureComponent2D->IsRegistered())
	{
		CaptureComponent2D->RegisterComponent();
	}

	// Zero the capture component's local transform so it sits exactly on the
	// actor root (sensor pose == actor pose + RelativeOffset).
	CaptureComponent2D->SetRelativeLocation(FVector::ZeroVector);
	CaptureComponent2D->SetRelativeRotation(FRotator::ZeroRotator);
	// Make sure we render all scene primitives (no inherited hidden/show-only).
	CaptureComponent2D->HiddenActors.Empty();
	CaptureComponent2D->ShowOnlyActors.Empty();

	CreateRenderTarget();

	// Configure capture source / showflags BEFORE binding the texture target,
	// so the capture pipeline is (re)initialised against the right source.
	ConfigureCaptureComponent();

	CaptureComponent2D->TextureTarget = CaptureRenderTarget;
	CaptureComponent2D->FOVAngle = FOV;
	CaptureComponent2D->UpdateContent();

	// Do one initial capture so the target is populated before we read it.
	CaptureComponent2D->CaptureScene();
}

void ASimCaptureSensorActor::ConfigureCaptureComponent()
{
	CaptureComponent2D->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives;
}

void ASimCaptureSensorActor::HidePrimitives(
	const TArray<UPrimitiveComponent*>& Components)
{
	if (!CaptureComponent2D)
	{
		return;
	}
	for (UPrimitiveComponent* Component : Components)
	{
		CaptureComponent2D->HideComponent(Component);
	}
}

void ASimCaptureSensorActor::ApplyEgoTransform(const FTransform& EgoWorldTransform)
{
	// World = Ego * RelativeOffset  (sensor sits at ego + offset).
	SetActorTransform(RelativeOffset * EgoWorldTransform);
}

void ASimCaptureSensorActor::BeginPlay()
{
	Super::BeginPlay();
}

void ASimCaptureSensorActor::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	Super::EndPlay(EndPlayReason);
}
