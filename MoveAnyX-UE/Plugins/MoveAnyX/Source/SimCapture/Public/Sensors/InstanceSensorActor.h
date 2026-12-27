// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "InstanceIdRegistry.h"
#include "InstanceSensorActor.generated.h"

class AActor;
class UMeshComponent;
class UHierarchicalInstancedStaticMeshComponent;
class UInstancedStaticMeshComponent;

struct FPerInstanceAnnotationRecord
{
	uint32 FirstId = 0;
	int32 InstanceCount = 0;
	FString ActorPath;
	FString ComponentPath;
	FString MeshPath;
	TWeakObjectPtr<UInstancedStaticMeshComponent> SourceComponent;
	TWeakObjectPtr<UHierarchicalInstancedStaticMeshComponent> SidecarComponent;
};


/** Native RGB24 instance capture. All cameras in a run share the same proxy set. */
UCLASS()
class SIMCAPTURE_API AInstanceSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()

public:
	AInstanceSensorActor();

	virtual void ConfigureCaptureComponent() override;
	virtual bool GetUseLinearGamma() const override { return true; }
	void SetAnnotationPrimitives(const TArray<UPrimitiveComponent*>& Components);

	/** Annotate all actors in the world with unique instance colours. */
	void AnnotateWorld(UWorld* World);

	/** Write a read-only snapshot of the current annotation state for debugging. */
	bool WriteDiagnostics(const FString& OutputDir) const;

	/** Write the compact rgb24 decoding table for this capture run. */
	bool WriteManifest(const FString& OutputDir) const;
	/** Return every annotation primitive that ordinary scene captures must hide. */
	void GetAnnotationPrimitives(TArray<UPrimitiveComponent*>& OutComponents) const;


	virtual void CaptureFrame(FFrameCaptureData& OutData) override;

	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	bool BuildPerInstanceAnnotation(UWorld* World);
	void DestroyPerInstanceAnnotation();
	bool HasPerInstanceRecord(const FString& ComponentPath) const;



	/** Actor-level colours assigned by the annotator during initialization. */
	TMap<FString, FColor> AnnotationColors;

	/** World for which AnnotationColors was captured. */
	TSharedPtr<FInstanceIdRegistry> InstanceRegistry;
	TArray<FPerInstanceAnnotationRecord> PerInstanceRecords;
	TArray<TWeakObjectPtr<UMeshComponent>> MaterialModeAnnotations;

	UPROPERTY()
	TObjectPtr<AActor> AnnotationRootActor;

	bool bAnnotationReady = false;
	double AnnotationBuildSeconds = 0.0;
	int64 AnnotationInstanceCount = 0;

	TWeakObjectPtr<UWorld> AnnotatedWorld;
};
