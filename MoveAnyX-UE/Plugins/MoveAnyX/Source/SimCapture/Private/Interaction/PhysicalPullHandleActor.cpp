// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "PhysicalPullHandleActor.h"

#include "Components/StaticMeshComponent.h"
#include "Components/SceneComponent.h"
#include "UObject/ConstructorHelpers.h"

APhysicalPullHandleActor::APhysicalPullHandleActor()
{
	PrimaryActorTick.bCanEverTick = false;
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Cube(
		TEXT("/Engine/BasicShapes/Cube.Cube"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Cylinder(
		TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));

	// A primitive root lets actor transforms follow Chaos simulation. The
	// demo places it on a supported path with the same visible dimensions
	// and hand-contact height as the animation cabinet.
	Body = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Body"));
	SetRootComponent(Body);
	Body->SetStaticMesh(Cube.Object);
	Body->SetMobility(EComponentMobility::Movable);
	Body->SetRelativeScale3D(FVector(1.00, 1.10, 1.00));
	Body->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	Body->SetLinearDamping(1.5f);
	Body->SetAngularDamping(50.0f);
	// Store the default offset without requesting a physical material during CDO construction.
	Body->BodyInstance.COMNudge = FVector(0.0, 0.0, -20.0);
	// Contact parts attach directly to the simulated body so auto-weld can
	// include them in the same rigid body. A SceneComponent intermediary made
	// the visible rail queryable but did not give it dependable Chaos contact.
	GripBar = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("GripBar"));
	GripBar->SetupAttachment(Body);
	GripBar->SetStaticMesh(Cylinder.Object);
	GripBar->SetMobility(EComponentMobility::Movable);
	GripBar->SetRelativeLocation(FVector(-63.0, 0.0, 35.0));
	GripBar->SetRelativeRotation(FRotator(0.0, 0.0, 90.0));
	GripBar->SetRelativeScale3D(FVector(0.08, 0.08, 0.70 / 1.10));
	GripBar->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
	GripBar->BodyInstance.bAutoWeld = true;

	LeftBracket = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LeftBracket"));
	LeftBracket->SetupAttachment(Body);
	LeftBracket->SetStaticMesh(Cube.Object);
	LeftBracket->SetMobility(EComponentMobility::Movable);
	LeftBracket->SetRelativeLocation(FVector(-56.0, -30.0 / 1.10, 35.0));
	LeftBracket->SetRelativeScale3D(FVector(0.12, 0.06 / 1.10, 0.06));
	LeftBracket->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
	LeftBracket->BodyInstance.bAutoWeld = true;

	RightBracket = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("RightBracket"));
	RightBracket->SetupAttachment(Body);
	RightBracket->SetStaticMesh(Cube.Object);
	RightBracket->SetMobility(EComponentMobility::Movable);
	RightBracket->SetRelativeLocation(FVector(-56.0, 30.0 / 1.10, 35.0));
	RightBracket->SetRelativeScale3D(FVector(0.12, 0.06 / 1.10, 0.06));
	RightBracket->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
	RightBracket->BodyInstance.bAutoWeld = true;
}
