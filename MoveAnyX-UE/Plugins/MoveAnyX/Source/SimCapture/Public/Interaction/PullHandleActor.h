// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "PullHandleActor.generated.h"

class UStaticMeshComponent;
class USceneComponent;

/** A low pullable cabinet with a collision-backed horizontal grab bar. */
UCLASS()
class SIMCAPTURE_API APullHandleActor : public AActor
{
	GENERATED_BODY()

public:
	APullHandleActor();

private:
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<USceneComponent> SceneRoot;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> Body;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> GripBar;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> LeftBracket;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> RightBracket;
};
