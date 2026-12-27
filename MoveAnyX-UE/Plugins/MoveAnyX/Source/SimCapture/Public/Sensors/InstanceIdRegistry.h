// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"

/** A contiguous rgb24 id range assigned to one instanced-mesh component. */
struct SIMCAPTURE_API FInstanceIdRange
{
	uint32 FirstId = 0;
	int32 InstanceCount = 0;
};

/**
 * Allocates stable, non-zero 24-bit instance ids for one PIE world.
 *
 * The registry is intentionally independent from capture cameras: cameras only
 * read ids that were assigned during world annotation.
 */
class SIMCAPTURE_API FInstanceIdRegistry
{
public:
	static constexpr uint32 BackgroundId = 0;
	static constexpr uint32 Rgb24MaxId = 0xFFFFFFu;

	explicit FInstanceIdRegistry(uint32 InMaxId = Rgb24MaxId);

	static FColor EncodeId(uint32 Id);
	static uint32 DecodeColor(const FColor& Color);

	bool RegisterActor(const FString& ActorPath, uint32& OutId);
	bool RegisterInstancedComponent(const FString& ComponentPath, int32 InstanceCount, uint32& OutFirstId);

	uint32 GetNextId() const { return NextId; }
	uint32 GetMaxId() const { return MaxId; }
	const TMap<FString, uint32>& GetActorIds() const { return ActorIds; }
	const TMap<FString, FInstanceIdRange>& GetInstancedRanges() const { return InstancedRanges; }

private:
	bool TryReserve(uint32 Count, uint32& OutFirstId);

	uint32 MaxId = Rgb24MaxId;
	uint32 NextId = 1;
	TMap<FString, uint32> ActorIds;
	TMap<FString, FInstanceIdRange> InstancedRanges;
};
