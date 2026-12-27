#include "MapCheckLibrary.h"

#include "EngineUtils.h"
#include "NavigationData.h"
#include "NavigationSystem.h"
#include "NavMesh/NavMeshBoundsVolume.h"
#include "NavMesh/RecastNavMesh.h"

FMapCheckReport UMapCheckLibrary::CheckCurrentMap(UWorld* World, bool bBuildNavigation)
{
	FMapCheckReport Report;
	if (!IsValid(World))
	{
		Report.Errors.Add(TEXT("world_invalid"));
		return Report;
	}
	Report.MapName = World->GetMapName();

	UNavigationSystemV1* Nav = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
	if (!IsValid(Nav))
	{
		Report.Errors.Add(TEXT("navigation_system_missing"));
		return Report;
	}
	if (bBuildNavigation)
	{
		// Commandlet/editor automation can reach this function immediately after
		// async level or collision-proxy imports. UE keeps navigation locked with
		// AsyncLoadLock (0x20) in that window, so Build() becomes a silent no-op.
		// An explicit MapCheck build request is the synchronization boundary: all
		// source assets are ready and transient startup locks may be released.
		Nav->RemoveNavigationBuildLock(
			ENavigationBuildLock::AsyncLoadLock,
			UNavigationSystemV1::ELockRemovalRebuildAction::NoRebuild);
		Nav->ReleaseInitialBuildingLock();
		Nav->Build();
	}

	for (TActorIterator<ANavigationData> It(World); It; ++It)
	{
		if (IsValid(*It)) ++Report.NavigationDataCount;
	}
	TArray<FBox> NavigationBounds;
	for (TActorIterator<ANavMeshBoundsVolume> It(World); It; ++It)
	{
		if (!IsValid(*It)) continue;
		++Report.NavigationBoundsCount;
		NavigationBounds.Add(It->GetComponentsBoundingBox(true));
	}
	if (Report.NavigationDataCount == 0)
	{
		Report.Errors.Add(TEXT("navigation_data_missing"));
	}
	if (Report.NavigationBoundsCount == 0)
	{
		Report.Errors.Add(TEXT("navmesh_bounds_missing"));
	}

	// Probe inside the authored navigation bounds rather than assuming every
	// level is centered on the world origin. Generated/imported maps may use an
	// arbitrary coordinate frame and room size.
	TArray<FVector> Probes;
	for (const FBox& Bounds : NavigationBounds)
	{
		if (!Bounds.IsValid) continue;
		const FVector Center = Bounds.GetCenter();
		const FVector BoxExtent = Bounds.GetExtent();
		Probes.Add(Center);
		const float XOffset = BoxExtent.X * 0.75f;
		const float YOffset = BoxExtent.Y * 0.75f;
		Probes.Add(Center + FVector(XOffset, YOffset, 0.0f));
		Probes.Add(Center + FVector(XOffset, -YOffset, 0.0f));
		Probes.Add(Center + FVector(-XOffset, YOffset, 0.0f));
		Probes.Add(Center + FVector(-XOffset, -YOffset, 0.0f));
	}
	const FVector Extent(25.0f, 25.0f, 1000.0f);
	int32 Projected = 0;
	float MaxOffset = 0.0f;
	for (const FVector& Probe : Probes)
	{
		FNavLocation NavPoint;
		if (!Nav->ProjectPointToNavigation(Probe, NavPoint, Extent)) continue;
		++Projected;
		FHitResult Hit;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(MapCheckFloor), false);
		const FVector TraceStart = NavPoint.Location + FVector(0, 0, 1000);
		const FVector TraceEnd = NavPoint.Location - FVector(0, 0, 1000);
		if (World->LineTraceSingleByChannel(Hit, TraceStart, TraceEnd, ECC_WorldStatic, Params))
		{
			MaxOffset = FMath::Max(MaxOffset, FMath::Abs(Hit.Location.Z - NavPoint.Location.Z));
		}
	}
	if (Projected == 0)
	{
		Report.Errors.Add(TEXT("navmesh_has_no_projectable_probe"));
	}
	else if (MaxOffset > 50.0f)
	{
		Report.MaximumSurfaceOffset = MaxOffset;
		Report.Errors.Add(FString::Printf(TEXT("navmesh_collision_surface_offset_cm_%.1f"), MaxOffset));
	}
	Report.MaximumSurfaceOffset = MaxOffset;
	Report.bValid = Report.Errors.Num() == 0;
	return Report;
}

FMapCheckReport UMapCheckLibrary::FixCurrentMap(UWorld* World)
{
	return CheckCurrentMap(World, true);
}
