// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "Modules/ModuleManager.h"

#include "AnimActionComponent.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Json.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonReader.h"
#include "MoveAnyXCommand.h"
static AActor* FindActorByNameArgs(UWorld* World, const FString& Name)
{
	if (!World) return nullptr;
	for (TActorIterator<AActor> It(World); It; ++It)
	{
		if (It->GetName() == Name) return *It;
	}
	return nullptr;
}

static UAnimActionComponent* GetOrCreateAnimAction(UWorld* World, const FString& ActorName)
{
	AActor* Actor = FindActorByNameArgs(World, ActorName);
	if (!Actor) return nullptr;
	UAnimActionComponent* C = Actor->FindComponentByClass<UAnimActionComponent>();
	if (IsValid(C)) return C;
	C = NewObject<UAnimActionComponent>(Actor);
	C->RegisterComponent();
	return C;
}

static FMoveAnyXCommandResult AnimPlayCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.AnimPlay <CharacterName> <json>"));
	FString ActorName = Args[0];
	FString Json = Args[1];

	// Parse [["jump",3],["crawl",5]] -> array of {name,count}.
	TArray<FAnimActionSpec> Actions;
	{
		TArray<TSharedPtr<FJsonValue>> Arr;
		auto Reader = TJsonReaderFactory<>::Create(Json);
		if (FJsonSerializer::Deserialize(Reader, Arr))
		{
			for (const TSharedPtr<FJsonValue>& Item : Arr)
			{
				const TArray<TSharedPtr<FJsonValue>>* Pair = nullptr;
				if (!Item->TryGetArray(Pair) || !Pair || Pair->Num() < 1) continue;
				FAnimActionSpec S;
				S.Name = (*Pair)[0]->AsString();
				S.Count = Pair->Num() > 1 ? (*Pair)[1]->AsNumber() : 1;
				Actions.Add(S);
			}
		}
		else
		{
			return FMoveAnyXCommandResult::Error(TEXT("bad json for /anim/play"));
		}
	}

	UAnimActionComponent* Comp = GetOrCreateAnimAction(World, ActorName);
	if (!IsValid(Comp))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("no anim component / actor %s"), *ActorName));

	Comp->PlayActions(Actions);
	return FMoveAnyXCommandResult::OK(TEXT("anim_started"));
}

static FMoveAnyXCommandResult AnimStopCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.AnimStop <CharacterName>"));
	FString ActorName = Args[0];
	UAnimActionComponent* Comp = GetOrCreateAnimAction(World, ActorName);
	if (IsValid(Comp))
	{
		Comp->StopAll();
		return FMoveAnyXCommandResult::OK(TEXT("anim_stopped"));
	}
	return FMoveAnyXCommandResult::Error(TEXT("no anim component"));
}

class FSimCaptureModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.AnimPlay"), TEXT("Play a queue of animations. Args: <Character> <json array [[name,count],...]>"), AnimPlayCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.AnimStop"), TEXT("Stop current animations. Args: <Character>"), AnimStopCmd);
	}
	virtual void ShutdownModule() override
	{
		IConsoleManager::Get().UnregisterConsoleObject(TEXT("MoveAnyX.AnimPlay"));
		IConsoleManager::Get().UnregisterConsoleObject(TEXT("MoveAnyX.AnimStop"));
	}
};

IMPLEMENT_MODULE(FSimCaptureModule, SimCapture)
