#pragma once

#include "CoreMinimal.h"

class UPoseableMeshComponent;
class USkeletalMesh;
class FJsonObject;

// LOD 0 material vertices bound predominantly to each semantic ankle subtree.
struct FReplaySoleGeometry
{
    struct FFoot
    {
        FName Ankle;
        FVector LocalUp = FVector::UpVector;
        TArray<int32> Vertices;
        TArray<int32> Heel, Toe;
    };
    struct FContact
    {
        bool bValid = false;
        FVector Sole = FVector::ZeroVector, Floor = FVector::ZeroVector, Normal = FVector::UpVector;
        float Gap = 0;
        int32 Vertex = INDEX_NONE;
    };

    bool Prepare(UPoseableMeshComponent* Mesh, FString& Error);
    FContact Measure(UPoseableMeshComponent* Mesh, int32 Side) const;
    void ReportSoleEnds(UPoseableMeshComponent* Mesh, int32 Side, const FContact& Contact,
        FJsonObject& Result) const;
    TSharedRef<FJsonObject> Read(UPoseableMeshComponent* Mesh);
    FFoot Feet[2];
private:
    TWeakObjectPtr<USkeletalMesh> CachedMesh;
};
