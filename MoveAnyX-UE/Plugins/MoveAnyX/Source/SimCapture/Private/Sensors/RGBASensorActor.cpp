// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "RGBASensorActor.h"

#include "Engine/TextureRenderTarget2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "RHICommandList.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "HAL/PlatformFileManager.h"

ARGBASensorActor::ARGBASensorActor()
{
}

void ARGBASensorActor::ConfigureCaptureComponent()
{
	Super::ConfigureCaptureComponent();
	CaptureComponent2D->CaptureSource = ESceneCaptureSource::SCS_FinalColorHDR;
	// Keep post-processing on; disabling it
	// can yield a black final-color capture on some pipelines.
	CaptureComponent2D->ShowFlags.SetPostProcessing(true);
}

void ARGBASensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	if (!CaptureComponent2D || !CaptureRenderTarget)
	{
		return;
	}

	// Actor transform was already synced to ego by CaptureManager (SetActorTransform),
	// which marks render state dirty — so a manual CaptureScene picks up the new pose.
	CaptureComponent2D->CaptureScene();
	FlushRenderingCommands();

	const int32 W = CaptureRenderTarget->SizeX;
	const int32 H = CaptureRenderTarget->SizeY;
	OutData.Size = FIntPoint(W, H);

	TArray<FColor> Pixels;
	FTextureRenderTargetResource* RTResource = CaptureRenderTarget->GameThread_GetRenderTargetResource();
	if (!RTResource)
	{
		return;
	}
	Pixels.SetNumUninitialized(W * H);
	if (RTResource->ReadPixels(Pixels, FReadSurfaceDataFlags(RCM_UNorm, CubeFace_MAX)))
	{
		OutData.RGB = MoveTemp(Pixels);
		OutData.bHasRGB = true;
	}
}

void ARGBASensorActor::SaveLiveView(const FString& Path)
{
	if (!CaptureComponent2D || !CaptureRenderTarget)
	{
		return;
	}
	CaptureComponent2D->CaptureScene();
	FlushRenderingCommands();

	const int32 W = CaptureRenderTarget->SizeX;
	const int32 H = CaptureRenderTarget->SizeY;
	if (W <= 0 || H <= 0)
	{
		return;
	}
	FTextureRenderTargetResource* RTResource = CaptureRenderTarget->GameThread_GetRenderTargetResource();
	if (!RTResource)
	{
		return;
	}
	TArray<FColor> Pixels;
	Pixels.SetNumUninitialized(W * H);
	if (RTResource->ReadPixels(Pixels, FReadSurfaceDataFlags(RCM_UNorm, CubeFace_MAX)))
	{
		const FImageView View(Pixels.GetData(), W, H);
		FImageUtils::SaveImageByExtension(*Path, View);
	}
}
