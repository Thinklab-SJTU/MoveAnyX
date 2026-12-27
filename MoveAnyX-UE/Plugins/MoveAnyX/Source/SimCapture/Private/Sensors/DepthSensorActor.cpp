// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "DepthSensorActor.h"

#include "Engine/TextureRenderTarget2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "RHICommandList.h"

ADepthSensorActor::ADepthSensorActor()
{
	// Depth target needs float precision.
	CaptureWidth = 640;
	CaptureHeight = 480;
	FOV = 90.0f;
}

void ADepthSensorActor::ConfigureCaptureComponent()
{
	Super::ConfigureCaptureComponent();
	CaptureComponent2D->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;
	// Keep default showflags, only
	// rely on the scene-depth capture source. Over-disabling flags (lighting,
	// fog, atmosphere) can yield an all-zero scene-depth buffer.
}

void ADepthSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	if (!CaptureComponent2D || !CaptureRenderTarget)
	{
		return;
	}

	CaptureComponent2D->CaptureScene();
	FlushRenderingCommands();

	const int32 W = CaptureRenderTarget->SizeX;
	const int32 H = CaptureRenderTarget->SizeY;
	const int32 NumPixels = W * H;
	OutData.Size = FIntPoint(W, H);

	TArray<FFloat16Color> FloatPixels;
	FTextureRenderTargetResource* RTResource = CaptureRenderTarget->GameThread_GetRenderTargetResource();
	if (!RTResource)
	{
		return;
	}
	RTResource->ReadFloat16Pixels(FloatPixels);
	if (FloatPixels.Num() < NumPixels)
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] depth read failed got %d want %d"), FloatPixels.Num(), NumPixels);
		return;
	}

	// One-shot diagnostic (debug aid): confirm the SceneDepth R channel carries
	// real view-space depth (cm) rather than 0..1 device depth. Fires only on the
	// first capture to avoid flooding the log.
	static int32 DiagCounter = 0;
	if (DiagCounter == 0 && (DiagCounter++ == 0))
	{
		for (int32 i = 0; i < 4 && i < NumPixels; ++i)
		{
			UE_LOG(LogTemp, Warning, TEXT("[SimCapture] depth px[%d] R=%.4f G=%.4f B=%.4f A=%.4f"),
				i,
				FloatPixels[i].R.GetFloat(),
				FloatPixels[i].G.GetFloat(),
				FloatPixels[i].B.GetFloat(),
				FloatPixels[i].A.GetFloat());
		}
		float Sum = 0, MaxVal = -1e9, MinVal = 1e9; int32 NonZero = 0;
		for (int32 i = 0; i < NumPixels; ++i)
		{
			const float V = FloatPixels[i].R.GetFloat();
			Sum += V;
			if (V != 0.0f) NonZero++;
			if (V > MaxVal) MaxVal = V;
			if (V < MinVal) MinVal = V;
		}
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] depth ch0(R) fmt=%d: min=%.4f max=%.4f mean=%.4f nonzero=%d"),
			(int32)CaptureRenderTarget->GetFormat(), MinVal, MaxVal, Sum / NumPixels, NonZero);
	}

	// Linearise normalised device depth (0..1) to camera-space meters.
	// NOTE: diagnostics show the SceneDepth R channel ALREADY carries real
	// view-space depth in cm (value range ~323..65504 for this scene), NOT a
	// normalised 0..1 device depth. So we directly scale cm -> m instead of
	// un-projecting (which would be numerically wrong for these magnitudes).
	const float Inv100 = 0.01f;
	OutData.Depth.SetNumUninitialized(NumPixels);
	for (int32 i = 0; i < NumPixels; ++i)
	{
		const float DepthCm = FloatPixels[i].R.GetFloat();
		OutData.Depth[i] = DepthCm > 0.0f ? DepthCm * Inv100 : 0.0f;
	}
	OutData.bHasDepth = true;
}
