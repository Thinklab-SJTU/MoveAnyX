#include "VertexSensorActor.h"
#include "SensorSurfaceQuery.h"
#include "Components/PoseableMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/SkinnedMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Containers/StringConv.h"
#include "Dom/JsonObject.h"
#include "Engine/SkinnedAsset.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "HAL/PlatformFileManager.h"
#include "Kismet/GameplayStatics.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "ProceduralMeshComponent.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace
{
bool IsTrackedSurface(const UPrimitiveComponent* Component)
{
    // Hidden animation samplers are not the final displayed pose. Segmentation
    // sidecars must not become targets even when owned by a tagged actor.
    return IsValid(Component) && Component->IsRegistered() && Component->IsVisible()
        && !Component->bHiddenInGame && Component->bRenderInMainPass
        && IsValid(Component->GetOwner()) && !Component->GetOwner()->IsHidden()
        && !Component->ComponentHasTag(TEXT("WalkAnywhere.SensorProxy"));
}

FString TopologyId(const UPrimitiveComponent* Component, const FString& AssetPath,
    int32 SectionIndex, int32 VertexCount, int32 SourceVertexOffset, const TArray<uint32>& Indices)
{
    FSHA1 Hasher;
    FTCHARToUTF8 AssetName(*AssetPath);
    Hasher.Update(reinterpret_cast<const uint8*>(AssetName.Get()), AssetName.Length());
    // A reconstructed component with the same name is a new track.
    const uint32 Identity = GetTypeHash(TWeakObjectPtr<const UPrimitiveComponent>(Component));
    Hasher.Update(reinterpret_cast<const uint8*>(&Identity), sizeof(Identity));
    Hasher.Update(reinterpret_cast<const uint8*>(&SectionIndex), sizeof(SectionIndex));
    Hasher.Update(reinterpret_cast<const uint8*>(&VertexCount), sizeof(VertexCount));
    Hasher.Update(reinterpret_cast<const uint8*>(&SourceVertexOffset), sizeof(SourceVertexOffset));
    if (!Indices.IsEmpty())
        Hasher.Update(reinterpret_cast<const uint8*>(Indices.GetData()), Indices.Num() * sizeof(uint32));
    Hasher.Final();
    uint8 Hash[FSHA1::DigestSize];
    Hasher.GetHash(Hash);
    return BytesToHex(Hash, FSHA1::DigestSize).ToLower();
}
}

AVertexSensorActor::AVertexSensorActor() {}
void AVertexSensorActor::InitializeSensor()
{
    CapturedChunks.Reset();
    LastCaptureMetadata = TEXT("{\"schema_version\":2,\"chunks\":[],\"errors\":[]}");
}

void AVertexSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
    CapturedChunks.Reset();
    TArray<TSharedPtr<FJsonValue>> Errors;
    TArray<AActor*> Actors;
    if (GetWorld())
        UGameplayStatics::GetAllActorsOfClassWithTag(GetWorld(), AActor::StaticClass(),
            TEXT("VertexTrackActor"), Actors);
    Actors.Sort([](const AActor& A, const AActor& B) { return A.GetPathName() < B.GetPathName(); });
    int32 VertexOffset = 0;
    auto Append = [&](UPrimitiveComponent* Component, int32 Section, int32 Lod,
        int32 SourceOffset, const FString& AssetPath, TArray<FVector>&& World,
        TArray<uint32>&& Indices)
    {
        if (World.IsEmpty() || Indices.IsEmpty()) return;
        FVertexCaptureChunk Chunk;
        Chunk.ActorName = Component->GetOwner()->GetName();
        Chunk.ComponentPath = Component->GetPathName();
        Chunk.ComponentType = Component->GetClass()->GetName();
        Chunk.SectionIndex = Section;
        Chunk.Lod = Lod;
        Chunk.VertexCount = World.Num();
        Chunk.VertexOffset = VertexOffset;
        Chunk.SourceVertexOffset = SourceOffset;
        Chunk.TopologyId = TopologyId(Component, AssetPath, Section, World.Num(), SourceOffset, Indices);
        Chunk.Indices = MoveTemp(Indices);
        VertexOffset += World.Num();
        OutData.ActorVertices.Add(FActorVertexData{Chunk.ActorName, MoveTemp(World)});
        CapturedChunks.Add(MoveTemp(Chunk));
        OutData.bHasVertices = true;
    };
    auto Error = [&](const UPrimitiveComponent* Component, const TCHAR* Reason)
    {
        Errors.Add(MakeShared<FJsonValueString>(Component->GetPathName() + TEXT(": ") + Reason));
    };
    for (AActor* Actor : Actors)
    {
        if (!IsValid(Actor) || Actor->IsHidden()) continue;
        TArray<UPrimitiveComponent*> Components;
        Actor->GetComponents<UPrimitiveComponent>(Components);
        Components.Sort([](const UPrimitiveComponent& A, const UPrimitiveComponent& B)
            { return A.GetPathName() < B.GetPathName(); });
        for (UPrimitiveComponent* Component : Components)
        {
            if (!IsTrackedSurface(Component)) continue;
            if (USkinnedMeshComponent* Mesh = Cast<USkinnedMeshComponent>(Component))
            {
                // Both SkeletalMesh and PoseableMesh inherit USkinnedMeshComponent.
                const USkinnedAsset* Asset = Mesh->GetSkinnedAsset();
                const FSkeletalMeshRenderData* RenderData = Asset ? Asset->GetResourceForRendering() : nullptr;
                if (!Asset) continue;
                if (!RenderData || !RenderData->LODRenderData.IsValidIndex(0))
                { Error(Component,TEXT("Skinned LOD0 render data is unavailable")); continue; }
                const FSkeletalMeshLODRenderData& LodData = RenderData->LODRenderData[0];
                const FSkinWeightVertexBuffer* Weights = Mesh->GetSkinWeightBuffer(0);
                if (!Weights || !Weights->GetDataVertexBuffer()->GetWeightData()
                    || !LodData.StaticVertexBuffers.PositionVertexBuffer.GetVertexData()
                    || !LodData.MultiSizeIndexContainer.IsIndexBufferValid())
                {
                    Error(Component, TEXT("LOD0 CPU vertex/index/skin-weight data is unavailable"));
                    continue;
                }
                if (Mesh->GetBaseComponent()->GetComponentSpaceTransforms().Num()
                    < Asset->GetRefBasesInvMatrix().Num())
                {
                    Error(Component, TEXT("Final component-space bone transforms are not initialized"));
                    continue;
                }
                TArray<FMatrix44f> Matrices;
                Mesh->CacheRefToLocalMatrices(Matrices);
                TArray<FVector3f> Positions;
                USkinnedMeshComponent::ComputeSkinnedPositions(Mesh, Positions, Matrices, LodData, *Weights);
                TArray<uint32> AllIndices;
                LodData.MultiSizeIndexContainer.GetIndexBuffer(AllIndices);
                const FTransform ToWorld = Mesh->GetComponentTransform();
                for (int32 SectionIndex = 0; SectionIndex < LodData.RenderSections.Num(); ++SectionIndex)
                {
                    const FSkelMeshRenderSection& Section = LodData.RenderSections[SectionIndex];
                    if (Section.bDisabled || !Section.NumTriangles || !Section.NumVertices
                        || !Mesh->IsMaterialSectionShown(Section.MaterialIndex, 0)) continue;
                    const uint64 EndVertex = uint64(Section.BaseVertexIndex) + Section.NumVertices;
                    const uint64 EndIndex = uint64(Section.BaseIndex) + uint64(Section.NumTriangles) * 3;
                    if (EndVertex > uint64(Positions.Num()) || EndIndex > uint64(AllIndices.Num()))
                    {
                        Error(Component, TEXT("LOD0 section indices exceed the CPU buffers"));
                        continue;
                    }
                    TArray<uint32> Indices;
                    bool Valid = true;
                    for (uint64 Index = Section.BaseIndex; Index < EndIndex; ++Index)
                    {
                        const uint32 Vertex = AllIndices[int32(Index)];
                        if (Vertex < Section.BaseVertexIndex || uint64(Vertex) >= EndVertex) { Valid = false; break; }
                        Indices.Add(Vertex - Section.BaseVertexIndex);
                    }
                    if (!Valid) { Error(Component, TEXT("LOD0 triangle references a vertex outside its section")); continue; }
                    TArray<FVector> World;
                    World.Reserve(Section.NumVertices);
                    for (uint64 Vertex = Section.BaseVertexIndex; Vertex < EndVertex; ++Vertex)
                        World.Add(ToWorld.TransformPosition(FVector(Positions[int32(Vertex)])));
                    Append(Component, SectionIndex, 0, Section.BaseVertexIndex, Asset->GetPathName(),
                        MoveTemp(World), MoveTemp(Indices));
                }
            }
            else if (UProceduralMeshComponent* Procedural = Cast<UProceduralMeshComponent>(Component))
            {
                const FTransform ToWorld = Procedural->GetComponentTransform();
                for (int32 SectionIndex = 0; SectionIndex < Procedural->GetNumSections(); ++SectionIndex)
                {
                    const FProcMeshSection* Section = Procedural->GetProcMeshSection(SectionIndex);
                    if (!Section || !Section->bSectionVisible || Section->ProcVertexBuffer.IsEmpty()
                        || Section->ProcIndexBuffer.IsEmpty()) continue;
                    bool Valid = Section->ProcIndexBuffer.Num() % 3 == 0;
                    for (uint32 Index : Section->ProcIndexBuffer)
                        Valid &= Index < uint32(Section->ProcVertexBuffer.Num());
                    if (!Valid) { Error(Component, TEXT("Procedural section contains invalid triangle indices")); continue; }
                    TArray<FVector> World;
                    World.Reserve(Section->ProcVertexBuffer.Num());
                    for (const FProcMeshVertex& Vertex : Section->ProcVertexBuffer)
                        World.Add(ToWorld.TransformPosition(Vertex.Position));
                    TArray<uint32> Indices = Section->ProcIndexBuffer;
                    Append(Component, SectionIndex, INDEX_NONE, 0, TEXT("procedural"), MoveTemp(World), MoveTemp(Indices));
                }
            }
            else if (UStaticMeshComponent* Static = Cast<UStaticMeshComponent>(Component))
            {
                // A tagged ordinary static component is also a tracked surface.
                // Do not collapse instanced meshes into one fictitious instance.
                if (Cast<UInstancedStaticMeshComponent>(Static))
                { Error(Component, TEXT("Instanced static mesh vertex identities are not supported")); continue; }
                const UStaticMesh* Asset=Static->GetStaticMesh();
                if (!Asset) continue;
                const FStaticMeshRenderData* RenderData=Asset->GetRenderData();
                if (!RenderData || !RenderData->LODResources.IsValidIndex(0))
                { Error(Component,TEXT("Static LOD0 render data is unavailable")); continue; }
                const FStaticMeshLODResources& Lod=RenderData->LODResources[0];
                const auto& Positions=Lod.VertexBuffers.PositionVertexBuffer;
                if (!Positions.GetVertexData() || !Lod.IndexBuffer.GetNumIndices())
                { Error(Component,TEXT("Static LOD0 CPU vertex/index data is unavailable")); continue; }
                const auto All=Lod.IndexBuffer.GetArrayView();
                const FTransform ToWorld=Static->GetComponentTransform();
                for (int32 SectionIndex=0; SectionIndex<Lod.Sections.Num(); ++SectionIndex)
                {
                    const FStaticMeshSection& Section=Lod.Sections[SectionIndex];
                    if (!Section.NumTriangles) continue;
                    const uint64 End=uint64(Section.FirstIndex)+uint64(Section.NumTriangles)*3;
                    if (End>uint64(All.Num()) || Section.MaxVertexIndex>=Positions.GetNumVertices()
                        || Section.MinVertexIndex>Section.MaxVertexIndex)
                    { Error(Component,TEXT("Static section references unavailable buffers")); continue; }
                    TArray<uint32> Indices; bool Valid=true;
                    for (uint64 I=Section.FirstIndex; I<End; ++I)
                    {
                        const uint32 Index=All[int32(I)];
                        if (Index<Section.MinVertexIndex || Index>Section.MaxVertexIndex) { Valid=false; break; }
                        Indices.Add(Index-Section.MinVertexIndex);
                    }
                    if (!Valid) { Error(Component,TEXT("Invalid static section indices")); continue; }
                    TArray<FVector> World;
                    for (uint32 I=Section.MinVertexIndex; I<=Section.MaxVertexIndex; ++I)
                        World.Add(ToWorld.TransformPosition(FVector(Positions.VertexPosition(I))));
                    Append(Component,SectionIndex,0,Section.MinVertexIndex,Asset->GetPathName(),MoveTemp(World),MoveTemp(Indices));
                }
            }
        }
    }
    TArray<TSharedPtr<FJsonValue>> Chunks;
    for (const FVertexCaptureChunk& Chunk : CapturedChunks)
    {
        auto Json = MakeShared<FJsonObject>();
        Json->SetStringField(TEXT("actor_name"), Chunk.ActorName);
        Json->SetStringField(TEXT("component_path"), Chunk.ComponentPath);
        Json->SetStringField(TEXT("component_type"), Chunk.ComponentType);
        Json->SetNumberField(TEXT("section_index"), Chunk.SectionIndex);
        Json->SetNumberField(TEXT("lod"), Chunk.Lod);
        Json->SetNumberField(TEXT("vertex_count"), Chunk.VertexCount);
        Json->SetNumberField(TEXT("vertex_offset"), Chunk.VertexOffset);
        Json->SetNumberField(TEXT("source_vertex_offset"), Chunk.SourceVertexOffset);
        Json->SetStringField(TEXT("topology_id"), Chunk.TopologyId);
        Chunks.Add(MakeShared<FJsonValueObject>(Json));
    }
    auto Metadata = MakeShared<FJsonObject>();
    Metadata->SetNumberField(TEXT("schema_version"), 2);
    Metadata->SetNumberField(TEXT("capture_sequence"), ++CaptureSequence);
    Metadata->SetStringField(TEXT("coordinate_space"), TEXT("ue_world_cm"));
    Metadata->SetNumberField(TEXT("total_vertices"), VertexOffset);
    Metadata->SetArrayField(TEXT("chunks"), Chunks);
    Metadata->SetArrayField(TEXT("errors"), Errors);
    LastCaptureMetadata.Reset();
    FJsonSerializer::Serialize(Metadata, TJsonWriterFactory<>::Create(&LastCaptureMetadata));
}

bool AVertexSensorActor::CollectAndSaveFaces(const FString& OutputDir)
{
    if (OutputDir.IsEmpty()) return false;
    FFrameCaptureData FrameData;
    CaptureFrame(FrameData);
    IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
    if (!PlatformFile.DirectoryExists(*OutputDir) && !PlatformFile.CreateDirectoryTree(*OutputDir)) return false;
    TUniquePtr<IFileHandle> File(PlatformFile.OpenWrite(*FPaths::Combine(OutputDir, TEXT("faces.bin"))));
    if (!File) return false;
    // Preserve FACE v1 framing. One record per vertex chunk; metadata supplies
    // component identities for actors with several surfaces.
    const uint32 Header[] = {0x45434146, 1, uint32(CapturedChunks.Num()), 0};
    if (!File->Write(reinterpret_cast<const uint8*>(Header), sizeof(Header))) return false;
    for (const FVertexCaptureChunk& Chunk : CapturedChunks)
    {
        FTCHARToUTF8 Name(*Chunk.ActorName);
        const uint32 ActorHeader[] = {uint32(Name.Length()), 1};
        const uint32 SectionHeader[] = {uint32(Chunk.SectionIndex), uint32(Chunk.Indices.Num() / 3)};
        if (!File->Write(reinterpret_cast<const uint8*>(ActorHeader), sizeof(ActorHeader))
            || !File->Write(reinterpret_cast<const uint8*>(Name.Get()), Name.Length())
            || !File->Write(reinterpret_cast<const uint8*>(SectionHeader), sizeof(SectionHeader))
            || !File->Write(reinterpret_cast<const uint8*>(Chunk.Indices.GetData()), Chunk.Indices.Num() * sizeof(uint32))) return false;
    }
    return FFileHelper::SaveStringToFile(LastCaptureMetadata,
        *FPaths::Combine(OutputDir, TEXT("faces_metadata.json")), FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

void AVertexSensorActor::ConfigureVertex() { InitializeSensor(); }
FString AVertexSensorActor::GetVertexCaptureMetadata() const { return LastCaptureMetadata; }

TArray<float> AVertexSensorActor::TraceVisibilityRays(FVector Origin,
    const TArray<FVector>& EndPoints, TArray<FString>& OutComponentPaths, FString& OutMetadata)
{
    OutComponentPaths.Reset();
    TArray<float> Distances;
    double Range=0.0;
    bool Valid=GetWorld() && !Origin.ContainsNaN() && EndPoints.Num()<=8192;
    for (const FVector& End : EndPoints)
    {
        Valid &= !End.ContainsNaN();
        Range=FMath::Max(Range,(End-Origin).Length());
    }
    if (!Valid || !FMath::IsFinite(Range) || Range<=0.0)
    {
        OutMetadata=TEXT("{\"errors\":[\"Invalid visibility rays (maximum 8192)\"]}");
        return Distances;
    }
    FSensorSurfaceQuery Query;
    if (!Query.Snapshot(GetWorld(),Origin,Range,this,nullptr,true))
    { OutMetadata=Query.Diagnostics(); return Distances; }
    FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCaptureVertexVisibility),true,this);
    Params.bTraceComplex=true;
    Distances.Reserve(EndPoints.Num()); OutComponentPaths.Reserve(EndPoints.Num());
    for (const FVector& End : EndPoints)
    {
        FHitResult Hit;
        // 10 micrometres at a triangle edge accommodates float32 capture/RPC
        // rounding of an exact vertex. This is not the 2 cm raster depth test.
        const bool Found=Query.Trace(GetWorld(),Origin,End,Params,Hit,nullptr,.001);
        Distances.Add(Found ? float(Hit.Distance*.01) : -1.0f);
        OutComponentPaths.Add(Found && Hit.GetComponent() ? Hit.GetComponent()->GetPathName() : FString());
    }
    OutMetadata=Query.Diagnostics();
    return Distances;
}

TArray<float> AVertexSensorActor::CaptureVertices(TArray<FString>& OutActorNames, TArray<int32>& OutVertexCounts)
{
    OutActorNames.Reset();
    OutVertexCounts.Reset();
    TArray<float> Result;
    FFrameCaptureData FrameData;
    CaptureFrame(FrameData);
    int64 FloatCount = 0;
    for (const FActorVertexData& Chunk : FrameData.ActorVertices) FloatCount += int64(Chunk.Vertices.Num()) * 3;
    if (FloatCount > MAX_int32)
    {
        UE_LOG(LogTemp, Error, TEXT("[VertexSensor] Vertex data exceeds TArray capacity."));
        LastCaptureMetadata = TEXT("{\"schema_version\":2,\"chunks\":[],\"errors\":[\"Vertex data exceeds TArray capacity\"]}");
        return Result;
    }
    Result.Reserve(int32(FloatCount));
    for (const FActorVertexData& Chunk : FrameData.ActorVertices)
    {
        OutActorNames.Add(Chunk.ActorName);
        OutVertexCounts.Add(Chunk.Vertices.Num());
        for (const FVector& Vertex : Chunk.Vertices)
        {
            Result.Add(float(Vertex.X)); Result.Add(float(Vertex.Y)); Result.Add(float(Vertex.Z));
        }
    }
    return Result;
}

TArray<float> AVertexSensorActor::CaptureVerticesWithMetadata(TArray<FString>& OutActorNames,
    TArray<int32>& OutVertexCounts, FString& OutMetadata)
{
    TArray<float> Result = CaptureVertices(OutActorNames, OutVertexCounts);
    OutMetadata = LastCaptureMetadata;
    return Result;
}
