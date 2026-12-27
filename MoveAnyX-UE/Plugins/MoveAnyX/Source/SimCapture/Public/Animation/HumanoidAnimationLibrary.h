// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "AnimActionComponent.h"
#include "HumanoidAnimationLibrary.generated.h"

class AActor;

/** Actor-reference based animation API intended for SPEAR and Blueprint callers. */
UCLASS()
class SIMCAPTURE_API UHumanoidAnimationLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Configure per-Ego retargeted action assets without changing the Ego mesh. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus ConfigureAnimationAssets(AActor* Humanoid, const TMap<FString, FString>& AnimationAssets);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus ConfigureAnimationTransition(AActor* Humanoid, float TransitionSeconds = 0.5f);

	/** Ground the current interaction clip at explicit ankle points. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus ConfigureGroundedFootLock(AActor* Humanoid,
		bool bEnable, FVector LeftAnchorWorld, FVector RightAnchorWorld,
		FVector PelvisTargetWorld = FVector::ZeroVector, float PelvisTargetAlpha = 0.0f,
		bool bMatchPelvisHeight = false);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus PlayAnimation(AActor* Humanoid, const FString& ActionName, bool bLoop = false);

	/** Replace the current animation schedule. SPEAR also exposes call_async/send_async variants. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus ScheduleAnimations(AActor* Humanoid, const TArray<FAnimActionSpec>& Actions);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	static FAnimActionStatus StopAnimation(AActor* Humanoid);

	UFUNCTION(BlueprintPure, Category = "Humanoid|Animation")
	static FAnimActionStatus GetAnimationStatus(AActor* Humanoid);

	static UAnimActionComponent* GetOrCreate(AActor* Humanoid);
};
