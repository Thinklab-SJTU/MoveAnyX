// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "PhysicalPullHandleActor.generated.h"

class UStaticMeshComponent;

/** Grounded cabinet whose root body moves as one rigid body during pull. */
UCLASS()
class SIMCAPTURE_API APhysicalPullHandleActor : public AActor
{
	GENERATED_BODY()

public:
	APhysicalPullHandleActor();

private:
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> Body;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> GripBar;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> LeftBracket;
	UPROPERTY(VisibleAnywhere)
	TObjectPtr<UStaticMeshComponent> RightBracket;
};
