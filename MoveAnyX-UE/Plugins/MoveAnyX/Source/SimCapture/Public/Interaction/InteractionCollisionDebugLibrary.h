// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "InteractionCollisionDebugLibrary.generated.h"

class AActor;

/** Read-only shape snapshots for recording the collision used by Push/Pull. */
UCLASS()
class SIMCAPTURE_API UInteractionCollisionDebugLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Local vertices of the actual Physics Asset and static-mesh collision shapes. */
	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction|Debug")
	static FString GetShapeDefinitions(AActor* Humanoid, AActor* PushTarget,
		AActor* PullTarget);

	/** World transforms and current collision enablement of those shapes. */
	UFUNCTION(BlueprintCallable, Category = "WalkAnywhere|Interaction|Debug")
	static FString GetShapeFrame(AActor* Humanoid, AActor* PushTarget,
		AActor* PullTarget);
};
