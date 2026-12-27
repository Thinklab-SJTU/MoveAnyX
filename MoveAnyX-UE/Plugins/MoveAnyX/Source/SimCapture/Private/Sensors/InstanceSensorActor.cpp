// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "InstanceSensorActor.h"

#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "RenderingThread.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/MeshComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/DateTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

AInstanceSensorActor::AInstanceSensorActor()
{
	CaptureWidth = 640;
	CaptureHeight = 480;
	FOV = 90.0f;
}

void AInstanceSensorActor::ConfigureCaptureComponent()
{
	auto* Capture = CaptureComponent2D.Get();
	Capture->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
	Capture->CaptureSource = ESceneCaptureSource::SCS_SceneColorHDR;
	Capture->ShowFlags.SetPostProcessing(false);
	Capture->ShowFlags.SetAntiAliasing(false);
	Capture->ShowFlags.SetAtmosphere(false);
	Capture->ShowFlags.SetFog(false);
	Capture->ShowFlags.SetLighting(false);
	Capture->ShowFlags.SetSkyLighting(false);
	Capture->ShowFlags.SetMotionBlur(false);
	Capture->ShowFlags.SetBloom(false);
	Capture->ShowFlags.SetTonemapper(false);
}

void AInstanceSensorActor::SetAnnotationPrimitives(const TArray<UPrimitiveComponent*>& Components)
{
	CaptureComponent2D->ClearShowOnlyComponents();
	for (UPrimitiveComponent* Component : Components)
	{
		if (IsValid(Component)) CaptureComponent2D->ShowOnlyComponent(Component);
	}
}

void AInstanceSensorActor::AnnotateWorld(UWorld* World)
{
	if (!World)
	{
		return;
	}
	bAnnotationReady = BuildPerInstanceAnnotation(World);
	if (bAnnotationReady)
	{
		TArray<UPrimitiveComponent*> Components;
		GetAnnotationPrimitives(Components);
		SetAnnotationPrimitives(Components);
	}
	if (!bAnnotationReady)
	{
		UE_LOG(LogTemp, Error,
			TEXT("[SimCapture] Instance sensor initialization failed"));
	}
}

bool AInstanceSensorActor::WriteDiagnostics(const FString& OutputDir) const
{
	UWorld* World = AnnotatedWorld.Get();
	if (!IsValid(World))
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] Cannot write instance diagnostics: annotated world is invalid"));
		return false;
	}

	TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetNumberField(TEXT("format_version"), 1);
	Root->SetStringField(TEXT("generated_at_utc"), FDateTime::UtcNow().ToIso8601());
	Root->SetStringField(TEXT("world"), World->GetPathName());
	Root->SetStringField(TEXT("sensor"), SensorLabel);
	Root->SetNumberField(TEXT("annotator_actor_color_count"), AnnotationColors.Num());

	TArray<TSharedPtr<FJsonValue>> Records;
	int32 MeshComponentCount = 0;
	int32 AnnotationComponentCount = 0;
	int32 MissingAnnotationComponentCount = 0;
	int32 HISMComponentCount = 0;
	int32 HISMInstanceCount = 0;
	int32 HISMWithOverlayCount = 0;

	for (TActorIterator<AActor> ActorIt(World); ActorIt; ++ActorIt)
	{
		AActor* Actor = *ActorIt;
		if (!IsValid(Actor) || Actor == AnnotationRootActor)
		{
			continue;
		}

		const FColor* ActorColor = AnnotationColors.Find(Actor->GetName());
		TArray<UMeshComponent*> MeshComponents;
		Actor->GetComponents<UMeshComponent>(MeshComponents);

		for (UMeshComponent* MeshComponent : MeshComponents)
		{
			if (!IsValid(MeshComponent))
			{
				continue;
			}
			++MeshComponentCount;

			UMeshComponent* AnnotationComponent = nullptr;
			TArray<USceneComponent*> AttachedChildren;
			MeshComponent->GetChildrenComponents(false, AttachedChildren);
			for (USceneComponent* Child : AttachedChildren)
			{
				if (UMeshComponent* Candidate = Cast<UMeshComponent>(Child); Candidate && Candidate->ComponentHasTag(TEXT("MoveAnyX.InstanceProxy")))
				{
					AnnotationComponent = Candidate;
					break;
				}
			}

			const bool bIsInstancedMesh = IsValid(
				Cast<UInstancedStaticMeshComponent>(MeshComponent));
			const bool bHasAnnotationComponent = IsValid(AnnotationComponent);
			if (bHasAnnotationComponent)
			{
				++AnnotationComponentCount;
			}
			else if (!bIsInstancedMesh)
			{
				++MissingAnnotationComponentCount;
			}

			FColor EffectiveColor = ActorColor ? *ActorColor : FColor::Black;
			FString ColorSource = ActorColor ? TEXT("actor_map") : TEXT("missing");
			if (bHasAnnotationComponent)
			{
				// The actor registry also supplies the proxy material color.
				ColorSource = TEXT("annotation_component");
			}

			UHierarchicalInstancedStaticMeshComponent* HISM = Cast<UHierarchicalInstancedStaticMeshComponent>(MeshComponent);
			const bool bIsHISM = IsValid(HISM);
			const int32 InstanceCount = bIsHISM ? HISM->GetInstanceCount() : 0;
			const bool bHasOverlay = bIsHISM && IsValid(HISM->GetOverlayMaterial());
			if (bIsHISM)
			{
				++HISMComponentCount;
				HISMInstanceCount += InstanceCount;
				if (bHasOverlay)
				{
					++HISMWithOverlayCount;
				}
			}

			TSharedRef<FJsonObject> Color = MakeShared<FJsonObject>();
			Color->SetNumberField(TEXT("r"), EffectiveColor.R);
			Color->SetNumberField(TEXT("g"), EffectiveColor.G);
			Color->SetNumberField(TEXT("b"), EffectiveColor.B);

			TSharedRef<FJsonObject> Record = MakeShared<FJsonObject>();
			Record->SetStringField(TEXT("actor_name"), Actor->GetName());
			Record->SetStringField(TEXT("actor_path"), Actor->GetPathName());
			Record->SetStringField(TEXT("actor_class"), Actor->GetClass()->GetPathName());
			Record->SetStringField(TEXT("component_name"), MeshComponent->GetName());
			Record->SetStringField(TEXT("component_path"), MeshComponent->GetPathName());
			Record->SetStringField(TEXT("component_class"), MeshComponent->GetClass()->GetPathName());
			Record->SetObjectField(TEXT("annotation_rgb"), Color);
			Record->SetStringField(TEXT("color_source"), ColorSource);
			Record->SetBoolField(TEXT("has_annotation_component"), bHasAnnotationComponent);
			Record->SetBoolField(TEXT("is_hism"), bIsHISM);
			Record->SetNumberField(TEXT("hism_instance_count"), InstanceCount);
			Record->SetBoolField(TEXT("has_overlay_material"), bHasOverlay);
			Record->SetBoolField(TEXT("has_per_instance_colors"), bIsInstancedMesh && HasPerInstanceRecord(MeshComponent->GetPathName()));
			if (bHasOverlay)
			{
				Record->SetStringField(TEXT("overlay_material"), HISM->GetOverlayMaterial()->GetPathName());
			}
			Records.Add(MakeShared<FJsonValueObject>(Record));
		}
	}

	TSharedRef<FJsonObject> Summary = MakeShared<FJsonObject>();
	Summary->SetNumberField(TEXT("mesh_components"), MeshComponentCount);
	Summary->SetNumberField(TEXT("annotation_components"), AnnotationComponentCount);
	Summary->SetNumberField(TEXT("missing_annotation_components"), MissingAnnotationComponentCount);
	Summary->SetNumberField(TEXT("hism_components"), HISMComponentCount);
	Summary->SetNumberField(TEXT("hism_instances"), HISMInstanceCount);
	Summary->SetNumberField(TEXT("hism_components_with_overlay"), HISMWithOverlayCount);
	Root->SetObjectField(TEXT("summary"), Summary);
	Root->SetArrayField(TEXT("components"), Records);

	FString JsonText;
	TSharedRef<TJsonWriter<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>> Writer =
		TJsonWriterFactory<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>::Create(&JsonText);
	if (!FJsonSerializer::Serialize(Root, Writer))
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] Failed to serialize instance diagnostics"));
		return false;
	}

	IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*OutputDir);
	const FString OutputPath = FPaths::Combine(OutputDir, TEXT("instance_debug.json"));
	if (!FFileHelper::SaveStringToFile(JsonText, *OutputPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] Failed to write instance diagnostics: %s"), *OutputPath);
		return false;
	}

	UE_LOG(LogTemp, Log,
		TEXT("[SimCapture] Instance diagnostics -> %s (mesh=%d, annotations=%d, HISM=%d/%d, overlays=%d)"),
		*OutputPath, MeshComponentCount, AnnotationComponentCount, HISMComponentCount, HISMInstanceCount, HISMWithOverlayCount);
	return true;
}

void AInstanceSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	if (!CaptureComponent2D || !CaptureRenderTarget) return;
	CaptureComponent2D->CaptureScene();
	FlushRenderingCommands();
	auto* Resource = CaptureRenderTarget->GameThread_GetRenderTargetResource();
	if (!Resource) return;
	FReadSurfaceDataFlags Flags(RCM_UNorm);
	Flags.SetLinearToGamma(false);
	OutData.Size = FIntPoint(CaptureRenderTarget->SizeX, CaptureRenderTarget->SizeY);
	OutData.bHasInstanceRGB = Resource->ReadPixels(OutData.InstanceRGB, Flags)
		&& OutData.InstanceRGB.Num() == OutData.Size.X * OutData.Size.Y;
	// SceneColorHDR stores inverse opacity in alpha. The PNG represents RGB24
	// labels and must remain opaque when a reader composites it.
	if (OutData.bHasInstanceRGB)
	{
		for (FColor& Pixel : OutData.InstanceRGB) Pixel.A = 255;
	}
}
