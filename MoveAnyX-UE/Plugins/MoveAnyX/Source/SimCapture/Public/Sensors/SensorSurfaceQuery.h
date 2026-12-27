#pragma once

#include "CoreMinimal.h"
#include "CollisionQueryParams.h"

class UWorld;
class UPrimitiveComponent;

/** Read-only LOD0 surface queries for meshes whose physics bodies do not describe
 * their displayed surface. No collision bodies, navigation obstacles or actors
 * are created. Ordinary world collision and these triangles share nearest-hit
 * ordering. Rebuilt at capture time to include paused/manual pose changes. */
class SIMCAPTURE_API FSensorSurfaceQuery
{
public:
    // Optical verification opts into static render geometry and excludes
    // physics-only/hidden occluders. Default LiDAR/Radar behavior is unchanged.
    bool Snapshot(UWorld* World, const FVector& Origin, double RangeCm,
        const AActor* Sensor, const UPrimitiveComponent* IgnoredMount,
        bool bIncludeStaticVisuals = false);
    bool Trace(UWorld* World, const FVector& Start, const FVector& End,
        FCollisionQueryParams Params, FHitResult& Hit, FVector* Velocity = nullptr,
        double SurfaceEdgeToleranceCm = 0.0) const;
    FString Diagnostics() const;
    void Reset();

private:
    struct FSurface
    {
        TWeakObjectPtr<UPrimitiveComponent> Component;
        TArray<FVector> Positions;
        TArray<uint32> Indices;
        TArray<FVector> Velocities;
    };
    struct FTriangle { FVector A, B, C; FBox Box; int32 Surface, Index; };
    struct FNode { FBox Box; int32 Begin=0, Count=0, Left=INDEX_NONE, Right=INDEX_NONE; };
    TArray<FSurface> Surfaces;
    TArray<FTriangle> Triangles;
    TArray<FNode> Nodes;
    TArray<FString> Errors;
    double PreviousTime = -1.0;
    double VelocityInterval = 0.0;
    TMap<TWeakObjectPtr<UPrimitiveComponent>, FTransform> RigidTransforms;
    TMap<TWeakObjectPtr<UPrimitiveComponent>, FTransform> PreviousRigidTransforms;
    bool bStaticVisuals = false;
    int32 BuildNode(int32 Begin, int32 Count);
};
