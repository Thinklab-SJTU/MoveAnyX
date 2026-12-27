// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "PullHandleActor.h"

#include "Components/StaticMeshComponent.h"
#include "Components/SceneComponent.h"
#include "UObject/ConstructorHelpers.h"

APullHandleActor::APullHandleActor()
{
	PrimaryActorTick.bCanEverTick = false;
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Cube(
		TEXT("/Engine/BasicShapes/Cube.Cube"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Cylinder(
		TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));

	SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("SceneRoot"));
	SetRootComponent(SceneRoot);
	Body = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Body"));
	Body->SetupAttachment(SceneRoot);
	Body->SetStaticMesh(Cube.Object);
	Body->SetMobility(EComponentMobility::Movable);
	Body->SetRelativeLocation(FVector(0.0, 0.0, 50.0));
	Body->SetRelativeScale3D(FVector(0.60, 1.10, 1.00));
	Body->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);

	GripBar = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("GripBar"));
	GripBar->SetupAttachment(SceneRoot);
	GripBar->SetStaticMesh(Cylinder.Object);
	GripBar->SetMobility(EComponentMobility::Movable);
	GripBar->SetRelativeLocation(FVector(-43.0, 0.0, 85.0));
	GripBar->SetRelativeRotation(FRotator(0.0, 0.0, 90.0));
	GripBar->SetRelativeScale3D(FVector(0.08, 0.08, 0.70));
	GripBar->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);

	LeftBracket = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LeftBracket"));
	LeftBracket->SetupAttachment(SceneRoot);
	LeftBracket->SetStaticMesh(Cube.Object);
	LeftBracket->SetMobility(EComponentMobility::Movable);
	LeftBracket->SetRelativeLocation(FVector(-36.0, -30.0, 85.0));
	LeftBracket->SetRelativeScale3D(FVector(0.12, 0.06, 0.06));
	LeftBracket->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);

	RightBracket = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("RightBracket"));
	RightBracket->SetupAttachment(SceneRoot);
	RightBracket->SetStaticMesh(Cube.Object);
	RightBracket->SetMobility(EComponentMobility::Movable);
	RightBracket->SetRelativeLocation(FVector(-36.0, 30.0, 85.0));
	RightBracket->SetRelativeScale3D(FVector(0.12, 0.06, 0.06));
	RightBracket->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
}
