// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "InstanceIdRegistry.h"

FInstanceIdRegistry::FInstanceIdRegistry(uint32 InMaxId)
	: MaxId(FMath::Min(InMaxId, Rgb24MaxId))
{
}

FColor FInstanceIdRegistry::EncodeId(uint32 Id)
{
	Id &= Rgb24MaxId;
	return FColor(
		static_cast<uint8>(Id & 0xFFu),
		static_cast<uint8>((Id >> 8u) & 0xFFu),
		static_cast<uint8>((Id >> 16u) & 0xFFu),
		255);
}

uint32 FInstanceIdRegistry::DecodeColor(const FColor& Color)
{
	return static_cast<uint32>(Color.R)
		| (static_cast<uint32>(Color.G) << 8u)
		| (static_cast<uint32>(Color.B) << 16u);
}

bool FInstanceIdRegistry::TryReserve(uint32 Count, uint32& OutFirstId)
{
	OutFirstId = BackgroundId;
	if (Count == 0 || NextId > MaxId)
	{
		return false;
	}

	const uint64 LastId = static_cast<uint64>(NextId) + static_cast<uint64>(Count) - 1u;
	if (LastId > MaxId)
	{
		return false;
	}

	OutFirstId = NextId;
	NextId = static_cast<uint32>(LastId + 1u);
	return true;
}

bool FInstanceIdRegistry::RegisterActor(const FString& ActorPath, uint32& OutId)
{
	OutId = BackgroundId;
	if (ActorPath.IsEmpty())
	{
		return false;
	}

	if (const uint32* ExistingId = ActorIds.Find(ActorPath))
	{
		OutId = *ExistingId;
		return true;
	}

	if (!TryReserve(1, OutId))
	{
		return false;
	}
	ActorIds.Add(ActorPath, OutId);
	return true;
}

bool FInstanceIdRegistry::RegisterInstancedComponent(
	const FString& ComponentPath,
	int32 InstanceCount,
	uint32& OutFirstId)
{
	OutFirstId = BackgroundId;
	if (ComponentPath.IsEmpty() || InstanceCount <= 0)
	{
		return false;
	}

	if (const FInstanceIdRange* ExistingRange = InstancedRanges.Find(ComponentPath))
	{
		if (ExistingRange->InstanceCount != InstanceCount)
		{
			return false;
		}
		OutFirstId = ExistingRange->FirstId;
		return true;
	}

	if (!TryReserve(static_cast<uint32>(InstanceCount), OutFirstId))
	{
		return false;
	}
	InstancedRanges.Add(ComponentPath, FInstanceIdRange{OutFirstId, InstanceCount});
	return true;
}