// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#include "WalkAnywhereTaskActors.h"

#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/PointLightComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "UObject/ConstructorHelpers.h"

namespace
{
UStaticMesh* CubeMesh()
{
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Finder(TEXT("/Engine/BasicShapes/Cube.Cube"));
	return Finder.Object;
}
UStaticMesh* CylinderMesh()
{
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Finder(TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
	return Finder.Object;
}
UStaticMesh* SphereMesh()
{
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Finder(TEXT("/Engine/BasicShapes/Sphere.Sphere"));
	return Finder.Object;
}
UMaterialInterface* EmissiveHandleMaterial()
{
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> Finder(
		// The unlit emissive material overexposes against the courtyard's sun
		// and makes a real lever indistinguishable from the white door leaf.
		// BasicShapeMaterial is lit and therefore preserves the plate, lever and
		// bolt silhouette in both the mechanical close-up and wide review view.
		TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	return Finder.Object;
}
void SetBox(UStaticMeshComponent* Part, UStaticMesh* Mesh, const FVector& Location,
	const FVector& SizeCm, bool bBlockPawn = true)
{
	Part->SetStaticMesh(Mesh);
	Part->SetRelativeLocation(Location);
	Part->SetRelativeScale3D(SizeCm / 100.0f);
	Part->SetMobility(EComponentMobility::Movable);
	Part->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	Part->SetCollisionObjectType(ECC_WorldDynamic);
	Part->SetCollisionResponseToAllChannels(ECR_Block);
	if (!bBlockPawn) Part->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
}
}

AWalkAnywhereHingedDoor::AWalkAnywhereHingedDoor()
{
	PrimaryActorTick.bCanEverTick = true;
	SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	SetRootComponent(SceneRoot);
	LeftJamb = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LeftJamb")); LeftJamb->SetupAttachment(SceneRoot);
	RightJamb = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("RightJamb")); RightJamb->SetupAttachment(SceneRoot);
	Header = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Header")); Header->SetupAttachment(SceneRoot);
	SetBox(LeftJamb, CubeMesh(), FVector(0, -52, 105), FVector(18, 12, 230));
	SetBox(RightJamb, CubeMesh(), FVector(0, 52, 105), FVector(18, 12, 230));
	SetBox(Header, CubeMesh(), FVector(0, 0, 218), FVector(18, 116, 14));
	// This runtime task actor supplies its own semantic approach and centred
	// crossing route. Baking the temporary jambs into Recast erodes the approach
	// by the capsule radius and projects a 35 cm interaction stance out to 55 cm.
	// Keep physical collision for the frame while allowing locomotion to reach
	// the authored stance; the scripted crossing remains collision-swept.
	LeftJamb->SetCanEverAffectNavigation(false);
	RightJamb->SetCanEverAffectNavigation(false);
	Header->SetCanEverAffectNavigation(false);

	Hinge = CreateDefaultSubobject<USceneComponent>(TEXT("Hinge"));
	Hinge->SetupAttachment(SceneRoot);
	Hinge->SetRelativeLocation(FVector(0, 46, 0));
	Leaf = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("DoorLeaf")); Leaf->SetupAttachment(Hinge);
	SetBox(Leaf, CubeMesh(), FVector(0, -46, 105), FVector(8, 90, 210));
	Leaf->SetCollisionResponseToChannel(ECC_Pawn, ECR_Block);
	// The closed leaf still blocks the pawn physically, but must not bake a
	// permanent detour into Recast.  Once the interaction opens it, navigation
	// should use the aperture between the jambs rather than route around frame.
	Leaf->SetCanEverAffectNavigation(false);

	HandlePivot = CreateDefaultSubobject<USceneComponent>(TEXT("HandlePivot"));
	// Attach handles to the unscaled hinge rather than the non-uniformly scaled
	// leaf mesh.  Children of Leaf inherited its (0.08, 0.9, 2.1) scale, which
	// shrank the lever into the panel and distorted its grip position.
	HandlePivot->SetupAttachment(Hinge);
	// The hinge is at local +Y and the leaf extends toward local -Y. Keep the
	// Put the handle clearly inside the latch side of the leaf.  The original
	// lever free-end was only 18 cm from the latch edge and read as if it sat
	// on the frame in a wide review view.  Keep the *base* 30 cm inside the
	// latch edge (and the free grasp point 42 cm inside): it is deliberately
	// more central than a conventional latch-side lever so a review camera
	// cannot confuse it with door-frame hardware.
	// This SMPL-X body's shoulder is roughly 138 cm above the floor and its
	// anatomical arm reach is about 53 cm.  At the closest valid NavMesh stance,
	// a normal lever centreline is normally installed at 900--1050 mm above
	// finished floor; use the 1000 mm datum.  The closed leaf's latch edge is
	// at local -91 cm from this hinge.  Accounting for the 120 mm lever, a
	// -61 cm pivot puts its base 30 cm and free grasp point 42 cm inside that
	// latch edge.
	// This also stays within the SMPL-X arm's natural reach at final stance.
	HandlePivot->SetRelativeLocation(FVector(8, -61, 100));
	HandlePlate = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("HandlePlate"));
	HandlePlate->SetupAttachment(Hinge);
	// Compact 80 x 100 mm rectangular rose/backplate, 60 mm thick in the
	// viewing axis for a legible but life-sized procedural model.
	SetBox(HandlePlate, CubeMesh(), FVector(5.0f, -61.0f, 100.0f),
		FVector(6.0f, 8.0f, 10.0f), false);
	HandlePlate->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	HandleKnob = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("HandleKnob")); HandleKnob->SetupAttachment(HandlePivot);
	HandleKnob->SetStaticMesh(SphereMesh()); HandleKnob->SetRelativeLocation(FVector(3,0,0));
	HandleKnob->SetRelativeScale3D(FVector(.05f,.05f,.05f));
	HandleKnob->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	HandleLever = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("HandleLever")); HandleLever->SetupAttachment(HandlePivot);
	// A 120 mm lever with a 20 mm grip is representative of a standard
	// passage lever; the procedural mesh's native cylinder is 100 cm long.
	HandleLever->SetStaticMesh(CylinderMesh()); HandleLever->SetRelativeLocation(FVector(3,6,0));
	HandleLever->SetRelativeRotation(FRotator(0,0,90)); HandleLever->SetRelativeScale3D(FVector(.02f,.02f,.12f));
	HandleLever->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	HandleGrip = CreateDefaultSubobject<USceneComponent>(TEXT("HandleGrip"));
	HandleGrip->SetupAttachment(HandlePivot);
	// The grasp follows the free end, so rotating the pivot produces a visible
	// downward hand trajectory instead of only changing a hidden hub rotation.
	HandleGrip->SetRelativeLocation(FVector(3,12,0));

	BackHandlePivot = CreateDefaultSubobject<USceneComponent>(TEXT("BackHandlePivot"));
	BackHandlePivot->SetupAttachment(Hinge);
	BackHandlePivot->SetRelativeLocation(FVector(-8, -61, 100));
	BackHandlePlate = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("BackHandlePlate"));
	BackHandlePlate->SetupAttachment(Hinge);
	SetBox(BackHandlePlate, CubeMesh(), FVector(-5.0f, -61.0f, 100.0f),
		FVector(6.0f, 8.0f, 10.0f), false);
	BackHandlePlate->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	BackHandleKnob = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("BackHandleKnob"));
	BackHandleKnob->SetupAttachment(BackHandlePivot);
	BackHandleKnob->SetStaticMesh(SphereMesh());
	BackHandleKnob->SetRelativeLocation(FVector(-3,0,0));
	BackHandleKnob->SetRelativeScale3D(FVector(.05f,.05f,.05f));
	BackHandleKnob->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	BackHandleLever = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("BackHandleLever"));
	BackHandleLever->SetupAttachment(BackHandlePivot);
	BackHandleLever->SetStaticMesh(CylinderMesh());
	BackHandleLever->SetRelativeLocation(FVector(-3,6,0));
	BackHandleLever->SetRelativeRotation(FRotator(0,0,90));
	BackHandleLever->SetRelativeScale3D(FVector(.02f,.02f,.12f));
	BackHandleLever->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	BackHandleGrip = CreateDefaultSubobject<USceneComponent>(TEXT("BackHandleGrip"));
	BackHandleGrip->SetupAttachment(BackHandlePivot);
	BackHandleGrip->SetRelativeLocation(FVector(-3,12,0));
	// A proper latch is deliberately modelled as its own moving tongue at the
	// leaf edge.  It protrudes into the fixed strike while locked and withdraws
	// visibly when the handle is pressed; this is the actual lock state used by
	// SetOpenAngleDegrees rather than decorative door trim.
	LatchBolt = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LatchBolt"));
	LatchBolt->SetupAttachment(Hinge);
	// Place the visual tongue on the handle-facing surface rather than on the
	// panel mid-plane.  A mid-plane bolt was physically present but completely
	// occluded by the front door skin in a real review camera.
	// A compact spring latch aligned with the spindle. The 25 mm bolt face and
	// 25 x 57 mm strike follow ordinary tubular passage-hardware faceplate
	// proportions instead of the former oversized showcase geometry.
	SetBox(LatchBolt, CubeMesh(), FVector(5.0f, -100.0f, 100.0f),
		FVector(2.5f, 1.3f, 2.5f), false);
	LatchBolt->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	LatchStrike = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LatchStrike"));
	LatchStrike->SetupAttachment(SceneRoot);
	SetBox(LatchStrike, CubeMesh(), FVector(4.0f, -55.0f, 100.0f),
		FVector(2.5f, 2.5f, 5.7f), false);
	LatchStrike->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	UMaterialInterface* HandleParentMaterial = EmissiveHandleMaterial();
	for (UStaticMeshComponent* HandlePart : {
		HandlePlate.Get(), HandleKnob.Get(), HandleLever.Get(),
		BackHandlePlate.Get(), BackHandleKnob.Get(), BackHandleLever.Get(),
		LatchBolt.Get(), LatchStrike.Get()})
	{
		if (HandlePart && HandleParentMaterial)
		{
			if (UMaterialInstanceDynamic* HandleMaterial = UMaterialInstanceDynamic::Create(
				HandleParentMaterial, this))
			{
				// The saturated amber stays legible in a wide shot and makes the
				// moving bolt distinguishable from the dark door leaf.
				const FLinearColor HandleColor(8.0f, 1.4f, 0.03f);
				HandleMaterial->SetVectorParameterValue(TEXT("BaseColor"), HandleColor);
				HandleMaterial->SetVectorParameterValue(TEXT("Color"), HandleColor);
				HandleMaterial->SetVectorParameterValue(TEXT("EmissiveColor"), HandleColor);
				HandlePart->SetMaterial(0, HandleMaterial);
			}
		}
	}
	InteractionFillLight = CreateDefaultSubobject<UPointLightComponent>(TEXT("InteractionFillLight"));
	InteractionFillLight->SetupAttachment(SceneRoot);
	// Light the back-side handle used by the demo from the same lateral side as
	// the detail camera.  Keeping the light close to handle height makes the
	// lever rotation readable against the dark door without flattening the room.
	InteractionFillLight->SetRelativeLocation(FVector(-70, -75, 120));
	InteractionFillLight->SetIntensity(6000.0f);
	InteractionFillLight->SetAttenuationRadius(240.0f);
	InteractionFillLight->SetLightColor(FLinearColor(1.0f, 0.88f, 0.72f));
	InteractionFillLight->SetCastShadows(false);
}

FVector AWalkAnywhereHingedDoor::GetHingeWorldLocation() const
{
	return Hinge ? Hinge->GetComponentLocation() : GetActorLocation();
}

FVector AWalkAnywhereHingedDoor::GetHandleWorldLocation(bool bBackSide) const
{
	const USceneComponent* Grip = bBackSide ? BackHandleGrip.Get() : HandleGrip.Get();
	return Grip ? Grip->GetComponentLocation() : GetActorLocation();
}

FVector AWalkAnywhereHingedDoor::GetHandleFingerDirectionWorld(const bool bBackSide) const
{
	const USceneComponent* Pivot = bBackSide ? BackHandlePivot.Get() : HandlePivot.Get();
	return Pivot ? Pivot->GetUpVector().GetSafeNormal() : FVector::UpVector;
}

FVector AWalkAnywhereHingedDoor::GetPushContactWorldLocation(
	const bool bBackSide) const
{
	if (!Hinge) return GetActorLocation();
	// Local X is the panel normal. Local -Y points from the hinge toward the
	// latch edge. The contact follows the rotating hinge just like the handle.
	return Hinge->GetComponentTransform().TransformPosition(
		FVector(bBackSide ? -4.5f : 4.5f, -70.0f, 118.0f));
}

FVector AWalkAnywhereHingedDoor::GetLeafForwardVector() const
{
	return Leaf ? Leaf->GetForwardVector().GetSafeNormal2D()
		: GetActorForwardVector().GetSafeNormal2D();
}

FVector AWalkAnywhereHingedDoor::GetDoorwayWorldLocation(const float SignedNormalDistanceCm) const
{
	return GetActorLocation() + GetActorForwardVector().GetSafeNormal2D() * SignedNormalDistanceCm;
}

void AWalkAnywhereHingedDoor::SetHandlePressAlpha(const float Alpha)
{
	HandlePressAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	// The lever extends from the latch toward the hinge along local +Y. In UE's
	// left-handed component frame positive roll lowers the free end. The latch
	// releases after roughly twenty degrees, matching HumanoidArena's mechanism
	// (its USD joint expresses the same motion with the opposite local sign).
	HandlePivot->SetRelativeRotation(FRotator(0, 0, 28.0f * HandlePressAlpha));
	BackHandlePivot->SetRelativeRotation(FRotator(0, 0, 28.0f * HandlePressAlpha));
	// Local -Y points from the hinge towards the jamb/strike.  Moving the bolt
	// along +Y retracts its realistic 15 mm throw before it is legal to swing.
	if (LatchBolt)
	{
		LatchBolt->SetRelativeLocation(FVector(5.0f,
			-100.0f + 1.5f * HandlePressAlpha, 100.0f));
	}
	if (HandlePressAlpha >= (20.0f / 28.0f))
	{
		bLatchReleased = true;
	}
	else if (HandlePressAlpha <= KINDA_SMALL_NUMBER
		&& FMath::Abs(CurrentAngle) <= KINDA_SMALL_NUMBER)
	{
		bLatchReleased = false;
	}
}

void AWalkAnywhereHingedDoor::SetOpenAngleDegrees(const float AngleDegrees)
{
	if (FMath::Abs(AngleDegrees) > KINDA_SMALL_NUMBER
		&& bHandlesVisible && !bLatchReleased)
	{
		// A handle-equipped leaf is mechanically latched.  Task code cannot
		// bypass the handle stage by writing the hinge angle directly.
		return;
	}
	// The interaction chooses the sign from the side on which the humanoid is
	// standing.  Opening away from that side keeps the moving handle inside the
	// arm's reach and removes the need to translate the whole character.
	CurrentAngle = FMath::Clamp(AngleDegrees, -120.0f, 120.0f);
	Hinge->SetRelativeRotation(FRotator(0, CurrentAngle, 0));
	bOpen = FMath::Abs(CurrentAngle) >= FMath::Abs(TargetAngle) - 0.5f;
	if (FMath::Abs(CurrentAngle) <= KINDA_SMALL_NUMBER
		&& HandlePressAlpha <= KINDA_SMALL_NUMBER)
	{
		bLatchReleased = false;
	}
}

void AWalkAnywhereHingedDoor::SetLeafBlocksPawn(const bool bBlocksPawn)
{
	Leaf->SetCollisionResponseToChannel(ECC_Pawn, bBlocksPawn ? ECR_Block : ECR_Ignore);
}

void AWalkAnywhereHingedDoor::SetHandlesVisible(const bool bVisible)
{
	bHandlesVisible = bVisible;
	for (UStaticMeshComponent* HandlePart : {
		HandlePlate.Get(), HandleKnob.Get(), HandleLever.Get(),
		BackHandlePlate.Get(), BackHandleKnob.Get(), BackHandleLever.Get(),
		LatchBolt.Get(), LatchStrike.Get()})
	{
		if (HandlePart) HandlePart->SetVisibility(bVisible, true);
	}
	if (bVisible && FMath::Abs(CurrentAngle) <= KINDA_SMALL_NUMBER
		&& HandlePressAlpha <= KINDA_SMALL_NUMBER)
	{
		bLatchReleased = false;
	}
}

bool AWalkAnywhereHingedDoor::StartOpening(float OpenAngleDegrees)
{
	if (bOpen) return true;
	if (!FMath::IsFinite(OpenAngleDegrees) || OpenAngleDegrees < 70.0f || OpenAngleDegrees > 120.0f) return false;
	TargetAngle = OpenAngleDegrees;
	Elapsed = 0.0f;
	bOpening = true;
	return true;
}

void AWalkAnywhereHingedDoor::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (!bOpening) return;
	Elapsed += DeltaSeconds;
	const float HandleAlpha = FMath::Clamp(Elapsed / 0.45f, 0.0f, 1.0f);
	SetHandlePressAlpha(HandleAlpha);
	const float SwingAlpha = FMath::Clamp((Elapsed - 0.35f) / 1.8f, 0.0f, 1.0f);
	const float Smooth = FMath::InterpEaseInOut(0.0f, 1.0f, SwingAlpha, 2.0f);
	SetOpenAngleDegrees(TargetAngle * Smooth);
	if (SwingAlpha >= 1.0f)
	{
		bOpening = false;
		bOpen = true;
	}
}

AWalkAnywhereButton::AWalkAnywhereButton()
{
	PrimaryActorTick.bCanEverTick = false;
	SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	SetRootComponent(SceneRoot);
	Housing = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Housing"));
	Housing->SetupAttachment(SceneRoot);
	// Keep the task button readable while making it small enough that the
	// humanoid must use a fingertip instead of hiding the target with its palm.
	SetBox(Housing, CubeMesh(), FVector::ZeroVector, FVector(9.0f, 26.0f, 32.0f));
	Housing->SetCanEverAffectNavigation(false);

	Plunger = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Plunger"));
	Plunger->SetupAttachment(SceneRoot);
	PlungerRestLocation = FVector(6.0f, 0.0f, 0.0f);
	SetBox(Plunger, CubeMesh(), PlungerRestLocation, FVector(6.0f, 18.0f, 18.0f), false);
	Plunger->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Plunger->SetCanEverAffectNavigation(false);

	ContactPoint = CreateDefaultSubobject<USceneComponent>(TEXT("ContactPoint"));
	// Plunger is a non-uniformly scaled cube.  Attaching the contact marker to
	// that mesh also scales its translation: the intended 3 cm half-depth became
	// 0.18 cm (3 * 0.06), placing the IK target 2.82 cm inside the visible face.
	// Keep semantic task markers under the unscaled root and move the marker with
	// the plunger explicitly in SetPressAlpha.
	ContactPoint->SetupAttachment(SceneRoot);
	ContactPoint->SetRelativeLocation(
		PlungerRestLocation + FVector(PlungerHalfDepthCm, 0.0f, 0.0f));

	IndicatorLight = CreateDefaultSubobject<UPointLightComponent>(TEXT("IndicatorLight"));
	IndicatorLight->SetupAttachment(SceneRoot);
	IndicatorLight->SetRelativeLocation(FVector(14.0f, 0.0f, 0.0f));
	IndicatorLight->SetAttenuationRadius(70.0f);
	IndicatorLight->SetIntensity(750.0f);
	IndicatorLight->SetLightColor(FLinearColor(1.0f, 0.16f, 0.03f));
	IndicatorLight->SetCastShadows(false);
}

FVector AWalkAnywhereButton::GetContactWorldLocation() const
{
	return ContactPoint ? ContactPoint->GetComponentLocation() : GetActorLocation();
}

FVector AWalkAnywhereButton::GetPressDirectionWorld() const
{
	return -GetActorForwardVector().GetSafeNormal();
}

float AWalkAnywhereButton::GetFaceRadiusCm() const
{
	const FVector HalfSize = Plunger->GetStaticMesh()->GetBounds().BoxExtent * Plunger->GetComponentScale().GetAbs();
	return FMath::Min(HalfSize.Y, HalfSize.Z);
}

void AWalkAnywhereButton::SetPressAlpha(const float Alpha)
{
	PressAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	const FVector PlungerLocation = PlungerRestLocation
		+ FVector(-PressTravelCm * PressAlpha, 0.0f, 0.0f);
	if (Plunger)
	{
		Plunger->SetRelativeLocation(PlungerLocation);
	}
	if (ContactPoint)
	{
		ContactPoint->SetRelativeLocation(
			PlungerLocation + FVector(PlungerHalfDepthCm, 0.0f, 0.0f));
	}
	const bool bNowPressed = PressAlpha >= TriggerAlpha;
	if (bNowPressed && !bPressed)
	{
		++PressCount;
		OnPressed.Broadcast();
	}
	bPressed = bNowPressed;
	if (IndicatorLight)
	{
		IndicatorLight->SetLightColor(bPressed
			? FLinearColor(0.02f, 1.0f, 0.08f)
			: FLinearColor(1.0f, 0.16f, 0.03f));
		IndicatorLight->SetIntensity(bPressed ? 1500.0f : 750.0f);
	}
}

AWalkAnywhereSofa::AWalkAnywhereSofa()
{
	PrimaryActorTick.bCanEverTick = false;
	SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("Root")); SetRootComponent(SceneRoot);
	SeatBase = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("SeatBase")); SeatBase->SetupAttachment(SceneRoot);
	SeatCushion = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("SeatCushion")); SeatCushion->SetupAttachment(SceneRoot);
	BackBase = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Back")); BackBase->SetupAttachment(SceneRoot);
	LeftArm = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("LeftArm")); LeftArm->SetupAttachment(SceneRoot);
	RightArm = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("RightArm")); RightArm->SetupAttachment(SceneRoot);
	SetBox(SeatBase, CubeMesh(), FVector(0,0,40), FVector(80,150,18), false);
	SetBox(SeatCushion, CubeMesh(), FVector(0,0,50), FVector(76,140,8), false);
	SeatBase->SetCanEverAffectNavigation(false);
	SeatCushion->SetCanEverAffectNavigation(false);
	SetBox(BackBase, CubeMesh(), FVector(-28,0,83), FVector(14,150,70));
	SetBox(LeftArm, CubeMesh(), FVector(0,-67,65), FVector(70,16,30));
	SetBox(RightArm, CubeMesh(), FVector(0,67,65), FVector(70,16,30));
	SeatCenterLocal = FVector(0,0,0);
	const FVector LegLocations[] = {
		FVector(25,-62,20), FVector(25,62,20), FVector(-25,-62,20), FVector(-25,62,20)};
	for (int32 I=0; I<4; ++I)
	{
		UStaticMeshComponent* Leg = CreateDefaultSubobject<UStaticMeshComponent>(*FString::Printf(TEXT("Support_%d"),I));
		Leg->SetupAttachment(SceneRoot); SetBox(Leg, CubeMesh(), LegLocations[I], FVector(8,8,40)); Supports.Add(Leg);
	}
}
