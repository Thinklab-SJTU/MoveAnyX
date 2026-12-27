// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "InstanceSensorActor.h"

#include "Components/SkeletalMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/SceneComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Actor.h"
#include "HAL/PlatformFileManager.h"
#include "HAL/PlatformTime.h"
#include "Materials/Material.h"
#include "Misc/DateTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace
{
TArray<TSharedPtr<FJsonValue>> MakeColorArray(uint32 Id)
{
    const FColor Color = FInstanceIdRegistry::EncodeId(Id);
    TArray<TSharedPtr<FJsonValue>> Values;
    Values.Reserve(3);
    Values.Add(MakeShared<FJsonValueNumber>(Color.R));
    Values.Add(MakeShared<FJsonValueNumber>(Color.G));
    Values.Add(MakeShared<FJsonValueNumber>(Color.B));
    return Values;
}
}

bool AInstanceSensorActor::BuildPerInstanceAnnotation(UWorld* World)
{
    if (!IsValid(World))
    {
        return false;
    }
    if (bAnnotationReady && AnnotatedWorld.Get() == World)
    {
        return true;
    }

    DestroyPerInstanceAnnotation();
    const double BuildStart = FPlatformTime::Seconds();

    TArray<UInstancedStaticMeshComponent*> Sources;
    TArray<AActor*> Actors;
    for (TActorIterator<AActor> ActorIt(World); ActorIt; ++ActorIt)
    {
        AActor* Actor = *ActorIt;
        if (!IsValid(Actor))
        {
            continue;
        }
        Actors.Add(Actor);

        TArray<UInstancedStaticMeshComponent*> ActorSources;
        Actor->GetComponents<UInstancedStaticMeshComponent>(ActorSources);
        for (UInstancedStaticMeshComponent* Source : ActorSources)
        {
            if (IsValid(Source)
                && IsValid(Source->GetStaticMesh())
                && Source->GetInstanceCount() > 0)
            {
                Sources.Add(Source);
            }
        }
    }

    Actors.Sort([](const AActor& Left, const AActor& Right)
    {
        return Left.GetPathName() < Right.GetPathName();
    });
    Sources.Sort([](
        const UInstancedStaticMeshComponent& Left,
        const UInstancedStaticMeshComponent& Right)
    {
        return Left.GetPathName() < Right.GetPathName();
    });


    InstanceRegistry = MakeShared<FInstanceIdRegistry>();
    AnnotationColors.Reset();

    UMaterial* PerInstanceMaterial = LoadObject<UMaterial>(
        nullptr,
        TEXT("/MoveAnyX/Materials/M_InstanceIdPerInstance.M_InstanceIdPerInstance"));
    if (!IsValid(PerInstanceMaterial))
    {
        UE_LOG(LogTemp, Error,
            TEXT("[SimCapture] Missing per-instance annotation material"));
        DestroyPerInstanceAnnotation();
        return false;
    }

    FActorSpawnParameters SpawnParameters;
    SpawnParameters.Name = MakeUniqueObjectName(
        World->PersistentLevel,
        AActor::StaticClass(),
        TEXT("SimCaptureInstanceAnnotationWorld"));
    SpawnParameters.ObjectFlags |= RF_Transient;
    SpawnParameters.SpawnCollisionHandlingOverride =
        ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    AnnotationRootActor = World->SpawnActor<AActor>(
        AActor::StaticClass(),
        FTransform::Identity,
        SpawnParameters);
    if (!IsValid(AnnotationRootActor))
    {
        UE_LOG(LogTemp, Error,
            TEXT("[SimCapture] Could not create instance annotation world actor"));
        DestroyPerInstanceAnnotation();
        return false;
    }

    USceneComponent* Root = NewObject<USceneComponent>(
        AnnotationRootActor,
        TEXT("InstanceAnnotationRoot"),
        RF_Transient);
    AnnotationRootActor->SetRootComponent(Root);
    AnnotationRootActor->AddInstanceComponent(Root);
    Root->RegisterComponent();

    PerInstanceRecords.Reserve(Sources.Num());
    AnnotationInstanceCount = 0;

    // The ID pass uses separate unlit meshes. Never mutate the original
    // mesh's materials or stencil state. Attachment keeps moving poses in sync.
    UMaterialInterface* IdMaterial = LoadObject<UMaterialInterface>(
        nullptr, TEXT("/MoveAnyX/Materials/M_ActorId.M_ActorId"));
    if (!IdMaterial)
    {
        UE_LOG(LogTemp, Error, TEXT("[SimCapture] Missing M_ActorId material"));
        DestroyPerInstanceAnnotation();
        return false;
    }
    // Never start a mask pass with the fallback material. Its RGB values
    // would be decoded as object identifiers, especially on a cold shader cache.
    IdMaterial->EnsureIsComplete();
    if (!Sources.IsEmpty()) PerInstanceMaterial->EnsureIsComplete();
    for (AActor* Actor : Actors)
    {
        TInlineComponentArray<UMeshComponent*> Meshes(Actor);
        UMaterialInstanceDynamic* ColorMaterial = nullptr;
        for (UMeshComponent* Mesh : Meshes)
        {
            if (!IsValid(Mesh) || !Mesh->IsRegistered() || !Mesh->IsVisible()
                || Mesh->IsA<UInstancedStaticMeshComponent>()
                || Mesh->ComponentHasTag(TEXT("WalkAnywhere.SensorProxy"))
                || Mesh->ComponentHasTag(TEXT("MoveAnyX.InstanceProxy"))) continue;
            UMeshComponent* Proxy = nullptr;
            if (auto* Static = Cast<UStaticMeshComponent>(Mesh); Static && Static->GetStaticMesh())
            {
                auto* Copy = NewObject<UStaticMeshComponent>(AnnotationRootActor, NAME_None, RF_Transient);
                Copy->SetStaticMesh(Static->GetStaticMesh());
                Proxy = Copy;
            }
            else if (auto* Skin = Cast<USkinnedMeshComponent>(Mesh); Skin && Skin->GetSkinnedAsset())
            {
                auto* Copy = NewObject<USkeletalMeshComponent>(AnnotationRootActor, NAME_None, RF_Transient);
                Copy->SetSkinnedAssetAndUpdate(Skin->GetSkinnedAsset());
                Copy->SetLeaderPoseComponent(Skin);
                Proxy = Copy;
            }
            if (!Proxy) continue;
            if (!ColorMaterial)
            {
                uint32 Id = 0;
                if (!InstanceRegistry->RegisterActor(Actor->GetPathName(), Id))
                {
                    DestroyPerInstanceAnnotation();
                    return false;
                }
                const FColor Color = FInstanceIdRegistry::EncodeId(Id);
                AnnotationColors.Add(Actor->GetName(), Color);
                ColorMaterial = UMaterialInstanceDynamic::Create(IdMaterial, AnnotationRootActor);
                ColorMaterial->SetVectorParameterValue(TEXT("IdColor"), FLinearColor(
                    Color.R / 255.f, Color.G / 255.f, Color.B / 255.f, 1.f));
            }
            AnnotationRootActor->AddInstanceComponent(Proxy);
            Proxy->ComponentTags.AddUnique(TEXT("MoveAnyX.InstanceProxy"));
            Proxy->ComponentTags.AddUnique(TEXT("WalkAnywhere.SensorProxy"));
            Proxy->SetMobility(EComponentMobility::Movable);
            Proxy->SetupAttachment(Mesh);
            Proxy->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Proxy->SetGenerateOverlapEvents(false);
            Proxy->SetCanEverAffectNavigation(false);
            Proxy->SetCastShadow(false);
            Proxy->SetVisibleInSceneCaptureOnly(true);
            for (int32 Slot = 0; Slot < FMath::Max(1, Proxy->GetNumMaterials()); ++Slot)
            {
                Proxy->SetMaterial(Slot, ColorMaterial);
            }
            Proxy->RegisterComponent();
            MaterialModeAnnotations.Add(Proxy);
        }
    }

    for (int32 ComponentIndex = 0; ComponentIndex < Sources.Num(); ++ComponentIndex)
    {
        UInstancedStaticMeshComponent* Source = Sources[ComponentIndex];
        const int32 InstanceCount = Source->GetInstanceCount();
        uint32 FirstId = 0;
        if (!InstanceRegistry->RegisterInstancedComponent(
            Source->GetPathName(), InstanceCount, FirstId))
        {
            UE_LOG(LogTemp, Error,
                TEXT("[SimCapture] rgb24 range allocation failed for %s (%d instances)"),
                *Source->GetPathName(),
                InstanceCount);
            DestroyPerInstanceAnnotation();
            return false;
        }

        const FName SidecarName = MakeUniqueObjectName(
            AnnotationRootActor,
            UHierarchicalInstancedStaticMeshComponent::StaticClass(),
            *FString::Printf(TEXT("InstanceAnnotation_%04d"), ComponentIndex));
        UHierarchicalInstancedStaticMeshComponent* Sidecar =
            NewObject<UHierarchicalInstancedStaticMeshComponent>(
                AnnotationRootActor,
                SidecarName,
                RF_Transient);
        AnnotationRootActor->AddInstanceComponent(Sidecar);
        Sidecar->SetupAttachment(Root);
        Sidecar->SetMobility(EComponentMobility::Movable);
        Sidecar->SetStaticMesh(Source->GetStaticMesh());
        Sidecar->ComponentTags.AddUnique(
            TEXT("SimCaptureInstanceAnnotationSidecar"));
        const int32 MaterialCount = FMath::Max(1, Sidecar->GetNumMaterials());
        for (int32 MaterialIndex = 0; MaterialIndex < MaterialCount; ++MaterialIndex)
        {
            Sidecar->SetMaterial(MaterialIndex, PerInstanceMaterial);
        }
        Sidecar->SetWorldTransform(Source->GetComponentTransform());
        Sidecar->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Sidecar->SetGenerateOverlapEvents(false);
        Sidecar->SetCanEverAffectNavigation(false);
        Sidecar->CastShadow = false;
        Sidecar->bCastDynamicShadow = false;
        Sidecar->bCastStaticShadow = false;
        Sidecar->bAffectDistanceFieldLighting = false;
        Sidecar->bAutoRebuildTreeOnInstanceChanges = false;
        Sidecar->NumCustomDataFloats = 3;
        Sidecar->SetCullDistances(
            Source->InstanceStartCullDistance,
            Source->InstanceEndCullDistance);
        Sidecar->SetVisibility(true, false);
        Sidecar->SetHiddenInGame(false, false);
        Sidecar->SetVisibleInSceneCaptureOnly(true);
        Sidecar->RegisterComponent();

        TArray<FTransform> Transforms;
        Transforms.SetNumUninitialized(InstanceCount);
        for (int32 InstanceIndex = 0; InstanceIndex < InstanceCount; ++InstanceIndex)
        {
            if (!Source->GetInstanceTransform(
                InstanceIndex, Transforms[InstanceIndex], false))
            {
                UE_LOG(LogTemp, Error,
                    TEXT("[SimCapture] Could not copy instance %d from %s"),
                    InstanceIndex,
                    *Source->GetPathName());
                DestroyPerInstanceAnnotation();
                return false;
            }
        }

        Sidecar->AddInstances(Transforms, false, false, false);
        if (Sidecar->GetInstanceCount() != InstanceCount)
        {
            UE_LOG(LogTemp, Error,
                TEXT("[SimCapture] Sidecar instance mismatch for %s: %d != %d"),
                *Source->GetPathName(),
                Sidecar->GetInstanceCount(),
                InstanceCount);
            DestroyPerInstanceAnnotation();
            return false;
        }

        Sidecar->PerInstanceSMCustomData.SetNumUninitialized(InstanceCount * 3);
        constexpr float OneOver255 = 1.0f / 255.0f;
        for (int32 InstanceIndex = 0; InstanceIndex < InstanceCount; ++InstanceIndex)
        {
            const FColor Color = FInstanceIdRegistry::EncodeId(
                FirstId + static_cast<uint32>(InstanceIndex));
            const int32 DataOffset = InstanceIndex * 3;
            Sidecar->PerInstanceSMCustomData[DataOffset] =
                Color.R * OneOver255;
            Sidecar->PerInstanceSMCustomData[DataOffset + 1] =
                Color.G * OneOver255;
            Sidecar->PerInstanceSMCustomData[DataOffset + 2] =
                Color.B * OneOver255;
        }
        Sidecar->BuildTreeIfOutdated(false, true);
        Sidecar->MarkRenderStateDirty();


        FPerInstanceAnnotationRecord Record;
        Record.FirstId = FirstId;
        Record.InstanceCount = InstanceCount;
        Record.ActorPath = Source->GetOwner()
            ? Source->GetOwner()->GetPathName()
            : FString();
        Record.ComponentPath = Source->GetPathName();
        Record.MeshPath = Source->GetStaticMesh()->GetPathName();
        Record.SourceComponent = Source;
        Record.SidecarComponent = Sidecar;
        PerInstanceRecords.Add(MoveTemp(Record));
        AnnotationInstanceCount += InstanceCount;

        if ((ComponentIndex + 1) % 50 == 0 || ComponentIndex + 1 == Sources.Num())
        {
            UE_LOG(LogTemp, Log,
                TEXT("[SimCapture] Per-instance foliage build %d/%d components, %lld instances"),
                ComponentIndex + 1,
                Sources.Num(),
                static_cast<long long>(AnnotationInstanceCount));
        }
    }

    AnnotationBuildSeconds = FPlatformTime::Seconds() - BuildStart;
    AnnotatedWorld = World;
    bAnnotationReady = true;
    UE_LOG(LogTemp, Log,
        TEXT("[SimCapture] Per-instance annotation ready: actors=%d components=%d instances=%lld ids=%u time=%.3fs"),
        InstanceRegistry->GetActorIds().Num(),
        PerInstanceRecords.Num(),
        static_cast<long long>(AnnotationInstanceCount),
        InstanceRegistry->GetNextId() - 1,
        AnnotationBuildSeconds);
    return true;
}

void AInstanceSensorActor::DestroyPerInstanceAnnotation()
{
    bAnnotationReady = false;
    AnnotationBuildSeconds = 0.0;
    AnnotationInstanceCount = 0;
    PerInstanceRecords.Reset();
    MaterialModeAnnotations.Reset();
    InstanceRegistry.Reset();

    if (IsValid(AnnotationRootActor))
    {
        AnnotationRootActor->Destroy();
    }
    AnnotationRootActor = nullptr;
}

void AInstanceSensorActor::GetAnnotationPrimitives(
    TArray<UPrimitiveComponent*>& OutComponents) const
{
    for (const TWeakObjectPtr<UMeshComponent>& WeakAnnotation : MaterialModeAnnotations)
    {
        if (UMeshComponent* Annotation = WeakAnnotation.Get())
        {
            OutComponents.Add(Annotation);
        }
    }

    for (const FPerInstanceAnnotationRecord& Record : PerInstanceRecords)
    {
        if (UHierarchicalInstancedStaticMeshComponent* Sidecar =
            Record.SidecarComponent.Get())
        {
            OutComponents.Add(Sidecar);
        }
    }
}

bool AInstanceSensorActor::HasPerInstanceRecord(const FString& ComponentPath) const
{
    return PerInstanceRecords.ContainsByPredicate(
        [&ComponentPath](const FPerInstanceAnnotationRecord& Record)
        {
            return Record.ComponentPath == ComponentPath;
        });
}

bool AInstanceSensorActor::WriteManifest(const FString& OutputDir) const
{
    UWorld* World = AnnotatedWorld.Get();
    if (!bAnnotationReady || !IsValid(World) || !InstanceRegistry.IsValid())
    {
        UE_LOG(LogTemp, Error,
            TEXT("[SimCapture] Instance manifest unavailable: registry is not ready"));
        return false;
    }

    TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
    Root->SetNumberField(TEXT("schema_version"), 1);
    Root->SetStringField(TEXT("encoding"), TEXT("rgb24_le"));
    Root->SetNumberField(TEXT("background_id"), 0);
    Root->SetStringField(TEXT("generated_at_utc"), FDateTime::UtcNow().ToIso8601());
    Root->SetStringField(TEXT("world"), World->GetPathName());
    Root->SetNumberField(TEXT("build_seconds"), AnnotationBuildSeconds);
    Root->SetNumberField(TEXT("instanced_component_count"), PerInstanceRecords.Num());
    Root->SetNumberField(TEXT("instanced_instance_count"), AnnotationInstanceCount);
    Root->SetNumberField(TEXT("max_assigned_id"), InstanceRegistry->GetNextId() - 1);

    TArray<FString> ActorPaths;
    InstanceRegistry->GetActorIds().GetKeys(ActorPaths);
    ActorPaths.Sort();

    TArray<TSharedPtr<FJsonValue>> ActorsJson;
    ActorsJson.Reserve(ActorPaths.Num());
    for (const FString& ActorPath : ActorPaths)
    {
        const uint32 Id = InstanceRegistry->GetActorIds().FindChecked(ActorPath);
        TSharedRef<FJsonObject> ActorJson = MakeShared<FJsonObject>();
        ActorJson->SetNumberField(TEXT("id"), Id);
        ActorJson->SetArrayField(TEXT("color"), MakeColorArray(Id));
        ActorJson->SetStringField(TEXT("actor_path"), ActorPath);
        ActorsJson.Add(MakeShared<FJsonValueObject>(ActorJson));
    }
    Root->SetArrayField(TEXT("actors"), ActorsJson);

    TArray<TSharedPtr<FJsonValue>> ComponentsJson;
    ComponentsJson.Reserve(PerInstanceRecords.Num());
    for (const FPerInstanceAnnotationRecord& Record : PerInstanceRecords)
    {
        TSharedRef<FJsonObject> ComponentJson = MakeShared<FJsonObject>();
        ComponentJson->SetNumberField(TEXT("first_id"), Record.FirstId);
        ComponentJson->SetNumberField(TEXT("instance_count"), Record.InstanceCount);
        ComponentJson->SetArrayField(TEXT("first_color"), MakeColorArray(Record.FirstId));
        ComponentJson->SetStringField(TEXT("actor_path"), Record.ActorPath);
        ComponentJson->SetStringField(TEXT("component_path"), Record.ComponentPath);
        ComponentJson->SetStringField(TEXT("mesh_path"), Record.MeshPath);
        ComponentsJson.Add(MakeShared<FJsonValueObject>(ComponentJson));
    }
    Root->SetArrayField(TEXT("instanced_components"), ComponentsJson);

    FString JsonText;
    TSharedRef<TJsonWriter<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>> Writer =
        TJsonWriterFactory<TCHAR, TPrettyJsonPrintPolicy<TCHAR>>::Create(&JsonText);
    if (!FJsonSerializer::Serialize(Root, Writer))
    {
        UE_LOG(LogTemp, Error,
            TEXT("[SimCapture] Failed to serialize instance manifest"));
        return false;
    }

    IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*OutputDir);
    const FString OutputPath =
        FPaths::Combine(OutputDir, TEXT("instance_manifest.json"));
    if (!FFileHelper::SaveStringToFile(
        JsonText,
        *OutputPath,
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
    {
        UE_LOG(LogTemp, Error,
            TEXT("[SimCapture] Failed to write instance manifest: %s"),
            *OutputPath);
        return false;
    }

    UE_LOG(LogTemp, Log,
        TEXT("[SimCapture] Instance manifest -> %s"),
        *OutputPath);
    return true;
}

void AInstanceSensorActor::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    DestroyPerInstanceAnnotation();
    Super::EndPlay(EndPlayReason);
}
