#pragma once
#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "VertexSensorActor.generated.h"

/** One contiguous vertex chunk. Indices address this chunk, not the whole actor. */
struct FVertexCaptureChunk
{
    FString ActorName, ComponentPath, ComponentType, TopologyId;
    int32 SectionIndex = INDEX_NONE;
    int32 Lod = INDEX_NONE;
    int32 VertexCount = 0;
    int32 VertexOffset = 0;
    int32 SourceVertexOffset = 0;
    TArray<uint32> Indices;
};

UCLASS()
class SIMCAPTURE_API AVertexSensorActor : public ASimCaptureSensorActor
{
    GENERATED_BODY()
public:
    AVertexSensorActor();
    virtual void InitializeSensor() override;
    virtual void CaptureFrame(FFrameCaptureData& OutData) override;
    /** Export the tracked render-mesh topology and matching chunk metadata. */
    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    bool CollectAndSaveFaces(const FString& OutputDir);

    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    void ConfigureVertex();

    /** Legacy layout: one name/count per chunk; names may repeat for multi-mesh actors. */
    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    TArray<float> CaptureVertices(TArray<FString>& OutActorNames, TArray<int32>& OutVertexCounts);

    /** Atomic world positions and component/section identities from one pose. */
    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    TArray<float> CaptureVerticesWithMetadata(TArray<FString>& OutActorNames,
        TArray<int32>& OutVertexCounts, FString& OutMetadata);

    /** Describes the last capture; does not evaluate a new pose. */
    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    FString GetVertexCaptureMetadata() const;

    /** Sparse, read-only geometric evidence for subpixel visibility ambiguities.
     * World-centimetre rays; return hit distances in metres (-1 for no hit).
     * Two-sided surfaces are evidence only, never an optical visibility label. */
    UFUNCTION(BlueprintCallable, Category="SimCapture|Vertex")
    TArray<float> TraceVisibilityRays(FVector Origin, const TArray<FVector>& EndPoints,
        TArray<FString>& OutComponentPaths, FString& OutMetadata);
private:
    TArray<FVertexCaptureChunk> CapturedChunks;
    FString LastCaptureMetadata = TEXT("{\"schema_version\":2,\"chunks\":[],\"errors\":[]}");
    uint64 CaptureSequence = 0;
};
