// Copyright Epic Games, Inc. All Rights Reserved.

#include "MoveAnyX.h"
#include "Modules/ModuleManager.h"
#include "Engine/World.h"
#include "Engine/Engine.h"
#include "EngineUtils.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/PlayerStart.h"
#include "HAL/IConsoleManager.h"
#include "MoveAnyXCommand.h"
#include "EgoCameraActor.h"
#include "NavigationSystem.h"
#include "GameFramework/PlayerController.h"
#include "AIController.h"
#include "Animation/AnimInstance.h"
#include "NavigationPath.h"
#include "Navigation/PathFollowingComponent.h"
#include "Blueprint/AIBlueprintHelperLibrary.h"
#include "CaptureManager.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "NavigationFootSurface.h"
#include "AnimationRuntime.h"
#include "Kismet/GameplayStatics.h"
#include "UObject/UObjectGlobals.h"
#include "UObject/UnrealType.h"
#include "Components/CapsuleComponent.h"
#include "Misc/PackageName.h"
#include "Misc/Paths.h"
#include "Animation/AnimClassInterface.h"
#include "Animation/AnimNode_SequencePlayer.h"
#include "Animation/AnimSequence.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "DrawDebugHelpers.h"
#include "EgoStairPolicy.h"
#include "EgoMotionTransitionPolicy.h"
#include "HumanoidLocomotionLibrary.h"
#include "EgoLocomotionCatalog.h"
#include "EgoTerrainAnimInstance.h"
#include "AnimNodes/AnimNode_IKRig.h"
#include "NavigationFootLock.h"

namespace EgoStairs { static void ResetAll(); }

// ── Persistent walk state (per character) ──────────────────────
struct FWalkState
{
	FName CharacterName;
	float ForwardVal;
	float RightVal;
	float WalkSpeed;
	// Path-following state
	TArray<FVector> PathPoints;
	int32 CurrentPathIdx;
	FVector FinalDestination;
	int32 RePathInterval;
	int32 TicksSinceLastRePath;
};

static TArray<FWalkState> WalkStates;
static FCriticalSection WalkStatesCS;

// ── Persistent turn (yaw) state (per character) ────────────────
struct FTurnState
{
	FName CharacterName;
	float YawVel;   // deg/sec around Z (+, right; -, left)
};
static TArray<FTurnState> TurnStates;
static FCriticalSection TurnStatesCS;

struct FHeadControlState
{
	FName CharacterName;
	FVector Current; // X=Pitch, Y=Yaw, Z=Roll, degrees
	FVector Target;
	float Speed; // deg/sec. <= 0 means snap.
	bool bSmooth;
};

static TArray<FHeadControlState> HeadStates;
static FCriticalSection HeadStatesCS;

struct FGroundFootSupport
{
	FVector Anchor = FVector::ZeroVector;
	float Alpha = 0.f;
	bool bContact = false;
	FVector WorldGoal = FVector::ZeroVector;
	bool bForefootAnchor = false;

	void UpdateContact(bool bPlanted, bool bForefoot, const FVector& Ankle, const FVector& PivotOffset)
	{
		if (bPlanted)
		{
			// The outgoing solver's goal can be beyond reach or partly released.
			// A new point of contact must start on the evaluated shoe.
			if (!bContact || bForefootAnchor != bForefoot)
				Anchor = Ankle + PivotOffset;
			bForefootAnchor = bForefoot;
			WorldGoal = Anchor - PivotOffset;
		}
		bContact = bPlanted;
	}
};

struct FLocomotionIKState
{
	FName CharacterName;
	int32 LocomotionMode = 0;
	int32 LastEvaluatedLocomotionMode = INDEX_NONE;
	float WalkGroundOffset = 0.0f;
	float WalkInterpSpeed = 18.0f;
	FVector LeftWalkOffset = FVector::ZeroVector;
	FVector RightWalkOffset = FVector::ZeroVector;
	FGroundFootSupport GroundFeet[2];
	bool bReleasingGroundTurnSupport = false;
	TWeakObjectPtr<USkeletalMesh> MeasuredSoleAsset;
	TArray<NavigationFootLock::FSoleSample> MeasuredSoles[2];
	TWeakObjectPtr<UAnimSequence> GroundSupportSequence;
	float GroundSupportHeight[2] = {0.f, 0.f};
	bool bGroundHasContactCurve[2] = {false, false};
	TWeakObjectPtr<USkeletalMesh> TurnFootMesh;
	FVector RigidForefootLocal[2] = {FVector::ZeroVector, FVector::ZeroVector};

	// Stair IK is intentionally independent from Walk IK. The hidden reference
	// mesh supplies the uncorrected stair pose; only the visible mesh receives
	// these offsets.
	TWeakObjectPtr<USkeletalMeshComponent> StairReferenceMesh;
	float StairGroundOffset = 5.0f; // SMPL ankle pivot to sole (cm), mode 1 only.
	float StairInterpSpeed = 18.0f;
	float StairContactOnHeight = 10.0f;
	float StairContactOffHeight = 22.0f;
	FVector LeftStairOffset = FVector::ZeroVector;
	FVector RightStairOffset = FVector::ZeroVector;
	float LeftStairAlpha = 0.0f;
	float RightStairAlpha = 0.0f;
	float PreviousLeftAnkleZ = 0.0f;
	float PreviousRightAnkleZ = 0.0f;
	float LeftLockedGroundZ = 0.0f;
	float RightLockedGroundZ = 0.0f;
	bool bHasPreviousStairPose = false;
	bool bStairReferenceReady = false;
	bool bLeftStairPlanted = false;
	bool bRightStairPlanted = false;
};

static TArray<FLocomotionIKState> LocomotionIKStates;
static FCriticalSection LocomotionIKStatesCS;

struct FPendingSceneEgo
{
	bool bPending = false;
	FString ClassSpec = TEXT("SMPLCharacter_C");
	FString ActorName = TEXT("SMPLCharacter_C_1");
	FString Mode = TEXT("fp+tp");
};

static FPendingSceneEgo PendingSceneEgo;
static FCriticalSection PendingSceneEgoCS;

static AActor* FindActorByName(UWorld* World, const FString& Name)
{
	for (TActorIterator<AActor> It(World); It; ++It)
	{
		if (It->GetName() == Name)
		{
			return *It;
		}
	}
	return nullptr;
}

static void ClearWalkStateFor(const FString& CharName)
{
	FScopeLock Lock(&WalkStatesCS);
	WalkStates.RemoveAll([&](const FWalkState& S) {
		return S.CharacterName == *CharName;
	});
}

static void ClearAllEgoRuntimeState()
{
	EgoStairs::ResetAll();
	{
		FScopeLock Lock(&WalkStatesCS);
		WalkStates.Reset();
	}
	{
		FScopeLock Lock(&TurnStatesCS);
		TurnStates.Reset();
	}
	{
		FScopeLock Lock(&HeadStatesCS);
		HeadStates.Reset();
	}
	{
		FScopeLock Lock(&LocomotionIKStatesCS);
		LocomotionIKStates.Reset();
	}
}

static FVector ClampHeadAngles(const FVector& Angles)
{
	return FVector(
		FMath::Clamp(Angles.X, -60.0f, 60.0f),
		FMath::Clamp(Angles.Y, -80.0f, 80.0f),
		FMath::Clamp(Angles.Z, -30.0f, 30.0f));
}

static UAnimInstance* GetAnimInstanceForActor(AActor* Actor, FString& OutError)
{
	if (!IsValid(Actor))
	{
		OutError = TEXT("Cannot find actor");
		return nullptr;
	}

	USkeletalMeshComponent* Mesh = nullptr;
	if (ACharacter* Char = Cast<ACharacter>(Actor))
	{
		Mesh = Char->GetMesh();
	}
	if (!IsValid(Mesh))
	{
		Mesh = Actor->FindComponentByClass<USkeletalMeshComponent>();
	}
	if (!IsValid(Mesh))
	{
		OutError = TEXT("Cannot find skeletal mesh component");
		return nullptr;
	}

	UAnimInstance* Anim = Mesh->GetAnimInstance();
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return nullptr;
	}

	return Anim;
}

static FNumericProperty* FindAnimFloatLikeVariable(UAnimInstance* Anim, const TCHAR* VarName, FString& OutError)
{
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return nullptr;
	}

	FProperty* Property = FindFProperty<FProperty>(Anim->GetClass(), VarName);
	if (Property == nullptr)
	{
		OutError = FString::Printf(
			TEXT("Anim variable '%s' not found on %s. Add Float variables HeadPitch, HeadYaw, HeadRoll to the actor's AnimBP, compile, and save it."),
			VarName,
			*Anim->GetClass()->GetName());
		return nullptr;
	}

	FNumericProperty* NumericProperty = CastField<FNumericProperty>(Property);
	if (NumericProperty == nullptr || !NumericProperty->IsFloatingPoint())
	{
		OutError = FString::Printf(
			TEXT("Anim variable '%s' exists on %s but is not a floating point property."),
			VarName,
			*Anim->GetClass()->GetName());
		return nullptr;
	}

	return NumericProperty;
}

static bool SetAnimFloatVariable(UAnimInstance* Anim, const TCHAR* VarName, float Value, FString& OutError)
{
	FNumericProperty* Property = FindAnimFloatLikeVariable(Anim, VarName, OutError);
	if (Property == nullptr)
	{
		return false;
	}

	Property->SetFloatingPointPropertyValue(Property->ContainerPtrToValuePtr<void>(Anim), Value);
	return true;
}

static bool GetAnimFloatVariable(UAnimInstance* Anim, const TCHAR* VarName, float& OutValue)
{
	FString Error;
	FNumericProperty* Property = FindAnimFloatLikeVariable(Anim, VarName, Error);
	if (Property == nullptr)
	{
		return false;
	}

	OutValue = static_cast<float>(Property->GetFloatingPointPropertyValue(Property->ContainerPtrToValuePtr<void>(Anim)));
	return true;
}

static bool SetAnimVectorVariable(UAnimInstance* Anim, const TCHAR* VarName, const FVector& Value, FString& OutError)
{
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return false;
	}

	FStructProperty* Property = FindFProperty<FStructProperty>(Anim->GetClass(), VarName);
	if (Property == nullptr || Property->Struct != TBaseStructure<FVector>::Get())
	{
		OutError = FString::Printf(TEXT("Anim vector variable '%s' not found or is not FVector on %s."), VarName, *Anim->GetClass()->GetName());
		return false;
	}

	*Property->ContainerPtrToValuePtr<FVector>(Anim) = Value;
	return true;
}

static bool SetAnimBoolVariable(UAnimInstance* Anim, const TCHAR* VarName, bool Value, FString& OutError)
{
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return false;
	}

	FBoolProperty* Property = FindFProperty<FBoolProperty>(Anim->GetClass(), VarName);
	if (Property == nullptr)
	{
		OutError = FString::Printf(TEXT("Anim bool variable '%s' not found on %s."), VarName, *Anim->GetClass()->GetName());
		return false;
	}

	Property->SetPropertyValue(Property->ContainerPtrToValuePtr<void>(Anim), Value);
	return true;
}

static bool SetAnimIntegerVariable(UAnimInstance* Anim, const TCHAR* VarName, int64 Value, FString& OutError)
{
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return false;
	}

	FProperty* Property = FindFProperty<FProperty>(Anim->GetClass(), VarName);
	if (Property == nullptr)
	{
		OutError = FString::Printf(TEXT("Anim integer variable '%s' not found on %s."), VarName, *Anim->GetClass()->GetName());
		return false;
	}

	if (FNumericProperty* NumericProperty = CastField<FNumericProperty>(Property))
	{
		if (!NumericProperty->IsInteger())
		{
			OutError = FString::Printf(TEXT("Anim variable '%s' exists on %s but is not an integer property."), VarName, *Anim->GetClass()->GetName());
			return false;
		}
		NumericProperty->SetIntPropertyValue(NumericProperty->ContainerPtrToValuePtr<void>(Anim), Value);
		return true;
	}

	if (FEnumProperty* EnumProperty = CastField<FEnumProperty>(Property))
	{
		EnumProperty->GetUnderlyingProperty()->SetIntPropertyValue(EnumProperty->ContainerPtrToValuePtr<void>(Anim), Value);
		return true;
	}

	OutError = FString::Printf(TEXT("Anim variable '%s' exists on %s but is not integer-like."), VarName, *Anim->GetClass()->GetName());
	return false;
}

static bool GetAnimIntegerVariable(UAnimInstance* Anim, const TCHAR* VarName, int64& OutValue)
{
	if (!IsValid(Anim))
	{
		return false;
	}

	FProperty* Property = FindFProperty<FProperty>(Anim->GetClass(), VarName);
	if (FNumericProperty* NumericProperty = CastField<FNumericProperty>(Property))
	{
		if (NumericProperty->IsInteger())
		{
			OutValue = NumericProperty->GetSignedIntPropertyValue(
				NumericProperty->ContainerPtrToValuePtr<void>(Anim));
			return true;
		}
	}
	else if (FEnumProperty* EnumProperty = CastField<FEnumProperty>(Property))
	{
		OutValue = EnumProperty->GetUnderlyingProperty()->GetSignedIntPropertyValue(
			EnumProperty->ContainerPtrToValuePtr<void>(Anim));
		return true;
	}

	return false;
}

static bool ValidateHeadAnimVariables(UAnimInstance* Anim, FString& OutError)
{
	if (!IsValid(Anim))
	{
		OutError = TEXT("Cannot find anim instance");
		return false;
	}

	const TCHAR* RequiredVars[] = {
		TEXT("HeadPitch"),
		TEXT("HeadYaw"),
		TEXT("HeadRoll"),
	};
	for (const TCHAR* VarName : RequiredVars)
	{
		FString Error;
		if (FindAnimFloatLikeVariable(Anim, VarName, Error) == nullptr)
		{
			OutError = Error;
			return false;
		}
	}

	return true;
}

static bool ApplyHeadAnglesToActor(AActor* Actor, const FVector& Angles, FString& OutError)
{
	UAnimInstance* Anim = GetAnimInstanceForActor(Actor, OutError);
	if (!IsValid(Anim))
	{
		return false;
	}

	if (!ValidateHeadAnimVariables(Anim, OutError)) return false;
	if (!SetAnimFloatVariable(Anim, TEXT("HeadPitch"), Angles.X, OutError)) return false;
	if (!SetAnimFloatVariable(Anim, TEXT("HeadYaw"), Angles.Y, OutError)) return false;
	if (!SetAnimFloatVariable(Anim, TEXT("HeadRoll"), Angles.Z, OutError)) return false;
	return true;
}

static FVector ReadHeadAnglesFromActor(AActor* Actor)
{
	FString Error;
	UAnimInstance* Anim = GetAnimInstanceForActor(Actor, Error);
	if (!IsValid(Anim))
	{
		return FVector::ZeroVector;
	}

	float Pitch = 0.0f;
	float Yaw = 0.0f;
	float Roll = 0.0f;
	GetAnimFloatVariable(Anim, TEXT("HeadPitch"), Pitch);
	GetAnimFloatVariable(Anim, TEXT("HeadYaw"), Yaw);
	GetAnimFloatVariable(Anim, TEXT("HeadRoll"), Roll);
	return ClampHeadAngles(FVector(Pitch, Yaw, Roll));
}

static UClass* ResolveActorClass(const FString& ClassSpec)
{
	if (UClass* LoadedClass = FindFirstObjectSafe<UClass>(*ClassSpec))
	{
		return LoadedClass;
	}

	if (UClass* LoadedClass = StaticLoadClass(AActor::StaticClass(), nullptr, *ClassSpec))
	{
		return LoadedClass;
	}

	if (ClassSpec.StartsWith(TEXT("/Game/")) && !ClassSpec.EndsWith(TEXT("_C")))
	{
		const FString GeneratedClassPath = ClassSpec + TEXT("_C");
		return StaticLoadClass(AActor::StaticClass(), nullptr, *GeneratedClassPath);
	}

	return nullptr;
}

static bool ResolveMapPackageName(const FString& MapSpec, FString& OutPackageName, FString& OutError)
{
	FString Candidate = MapSpec.TrimStartAndEnd();
	Candidate.RemoveFromStart(TEXT("\""));
	Candidate.RemoveFromEnd(TEXT("\""));

	if (Candidate.EndsWith(TEXT(".umap")))
	{
		FString LongPackageName;
		if (FPackageName::TryConvertFilenameToLongPackageName(Candidate, LongPackageName))
		{
			Candidate = LongPackageName;
		}
	}

	const int32 DotIndex = Candidate.Find(TEXT("."));
	if (DotIndex != INDEX_NONE)
	{
		Candidate = Candidate.Left(DotIndex);
	}

	if (!Candidate.StartsWith(TEXT("/Game/")))
	{
		OutPackageName = Candidate;
		return true;
	}

	const FString MapFilename = FPackageName::LongPackageNameToFilename(
		Candidate,
		FPackageName::GetMapPackageExtension());
	if (!FPaths::FileExists(MapFilename))
	{
		OutError = FString::Printf(TEXT("Map package does not exist on disk: %s -> %s"),
			*Candidate, *MapFilename);
		return false;
	}

	OutPackageName = Candidate;
	return true;
}

static FMoveAnyXCommandResult SceneOpenCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SceneOpen <LevelName>"));

	FString LevelName;
	FString Error;
	if (!ResolveMapPackageName(Args[0], LevelName, Error))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	ClearAllEgoRuntimeState();
	UGameplayStatics::OpenLevel(World, FName(*LevelName), true);
	return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("opening_level %s"), *LevelName));
}

static FMoveAnyXCommandResult SceneSpawnEgoCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 6)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SceneSpawnEgo <ClassNameOrPath> <ActorName> <X> <Y> <Z> <Yaw>"));

	const FString ClassSpec = Args[0];
	const FString ActorName = Args[1];
	const float X = FCString::Atof(*Args[2]);
	const float Y = FCString::Atof(*Args[3]);
	const float Z = FCString::Atof(*Args[4]);
	const float Yaw = FCString::Atof(*Args[5]);

	if (IsValid(FindActorByName(World, ActorName)))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Actor '%s' already exists"), *ActorName));
	}

	UClass* ActorClass = ResolveActorClass(ClassSpec);
	if (!IsValid(ActorClass))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Cannot resolve actor class '%s'"), *ClassSpec));
	}

	FActorSpawnParameters SP;
	SP.Name = FName(*ActorName);
	SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	AActor* Actor = World->SpawnActor<AActor>(
		ActorClass,
		FVector(X, Y, Z),
		FRotator(0.0f, Yaw, 0.0f),
		SP);
	if (!IsValid(Actor))
	{
		return FMoveAnyXCommandResult::Error(TEXT("Failed to spawn ego actor"));
	}

	if (ACharacter* Char = Cast<ACharacter>(Actor))
	{
		if (UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement())
		{
			MoveComp->bRunPhysicsWithNoController = true;
			MoveComp->SetMovementMode(MOVE_Walking);
		}
		Char->bUseControllerRotationYaw = false;
	}

	return FMoveAnyXCommandResult::OK(Actor->GetName());
}

static AEgoCameraActor* SpawnSceneEgoCamera(
	UWorld* World,
	AActor* EgoActor,
	const FString& Label,
	float OffsetX, float OffsetY, float OffsetZ,
	float Pitch, float Yaw, float Roll)
{
	FActorSpawnParameters SP;
	SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	AEgoCameraActor* Cam = World->SpawnActor<AEgoCameraActor>(
		EgoActor->GetActorLocation(),
		FRotator::ZeroRotator,
		SP);
	if (IsValid(Cam))
	{
		Cam->CameraLabel = Label;
		Cam->AttachToEgoActor(EgoActor, OffsetX, OffsetY, OffsetZ, Pitch, Yaw, Roll);
	}
	return Cam;
}

static AEgoCameraActor* SpawnSceneBoneCamera(
	UWorld* World,
	AActor* EgoActor,
	const FString& Label,
	const FString& BoneName,
	float OffsetX, float OffsetY, float OffsetZ)
{
	FActorSpawnParameters SP;
	SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	AEgoCameraActor* Cam = World->SpawnActor<AEgoCameraActor>(
		EgoActor->GetActorLocation(),
		FRotator::ZeroRotator,
		SP);
	if (IsValid(Cam))
	{
		Cam->CameraLabel = Label;
		Cam->AttachToEgoBone(EgoActor, BoneName, OffsetX, OffsetY, OffsetZ);
	}
	return Cam;
}

static FMoveAnyXCommandResult SceneSetupEgoCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SceneSetupEgo <ActorName> <fp|tp|fp+tp>"));

	const FString ActorName = Args[0];
	const FString Mode = Args[1].ToLower();
	AActor* EgoActor = FindActorByName(World, ActorName);
	if (!IsValid(EgoActor))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Actor '%s' not found"), *ActorName));
	}

	for (TActorIterator<AEgoCameraActor> It(World); It; ++It)
	{
		It->Destroy();
	}

	int32 NumSpawned = 0;
	if (Mode == TEXT("fp") || Mode == TEXT("fp+tp"))
	{
		if (IsValid(SpawnSceneBoneCamera(World, EgoActor, TEXT("fp"), TEXT("head"), 0.0f, 0.0f, 0.0f)))
		{
			NumSpawned++;
		}
	}
	if (Mode == TEXT("tp") || Mode == TEXT("fp+tp"))
	{
		if (IsValid(SpawnSceneEgoCamera(World, EgoActor, TEXT("tp"), -300.0f, 0.0f, 200.0f, -15.0f, 0.0f, 0.0f)))
		{
			NumSpawned++;
		}
	}

	if (NumSpawned == 0)
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("No cameras spawned for mode '%s'"), *Mode));
	}
	return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("setup_ego %s cameras=%d"), *ActorName, NumSpawned));
}

static bool FindSceneSpawnTransform(UWorld* World, FTransform& OutTransform)
{
	if (!IsValid(World)) return false;

	for (TActorIterator<APlayerStart> It(World); It; ++It)
	{
		if (IsValid(*It))
		{
			OutTransform = It->GetActorTransform();
			return true;
		}
	}

	if (UNavigationSystemV1* NavSys = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World))
	{
		FNavLocation NavLoc;
		if (NavSys->GetRandomPointInNavigableRadius(FVector::ZeroVector, 20000.0f, NavLoc))
		{
			OutTransform = FTransform(FRotator::ZeroRotator, NavLoc.Location);
			return true;
		}
	}

	FHitResult Hit;
	const FVector Start(0.0f, 0.0f, 100000.0f);
	const FVector End(0.0f, 0.0f, -100000.0f);
	FCollisionQueryParams Params(SCENE_QUERY_STAT(SceneSpawnGroundTrace), false);
	if (World->LineTraceSingleByChannel(Hit, Start, End, ECC_WorldStatic, Params))
	{
		OutTransform = FTransform(FRotator::ZeroRotator, Hit.Location);
		return true;
	}

	return false;
}

static FMoveAnyXCommandResult SceneSpawnEgoAutoInWorld(
	UWorld* World,
	const FString& ClassSpec,
	const FString& ActorName,
	const FString& Mode)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	const FString NormalizedMode = Mode.ToLower();

	if (IsValid(FindActorByName(World, ActorName)))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Actor '%s' already exists"), *ActorName));
	}

	UClass* ActorClass = ResolveActorClass(ClassSpec);
	if (!IsValid(ActorClass))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Cannot resolve actor class '%s'"), *ClassSpec));
	}

	FTransform SpawnTransform;
	if (!FindSceneSpawnTransform(World, SpawnTransform))
	{
		return FMoveAnyXCommandResult::Error(TEXT("Could not find PlayerStart/NavMesh/ground spawn point"));
	}

	FVector SpawnLocation = SpawnTransform.GetLocation();
	if (const ACharacter* DefaultChar = Cast<ACharacter>(ActorClass->GetDefaultObject()))
	{
		if (const UCapsuleComponent* Capsule = DefaultChar->GetCapsuleComponent())
		{
			SpawnLocation.Z += Capsule->GetScaledCapsuleHalfHeight();
		}
	}

	ClearAllEgoRuntimeState();

	FActorSpawnParameters SP;
	SP.Name = FName(*ActorName);
	SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	AActor* Actor = World->SpawnActor<AActor>(
		ActorClass,
		SpawnLocation,
		SpawnTransform.Rotator(),
		SP);
	if (!IsValid(Actor))
	{
		return FMoveAnyXCommandResult::Error(TEXT("Failed to spawn ego actor"));
	}

	if (ACharacter* Char = Cast<ACharacter>(Actor))
	{
		if (UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement())
		{
			MoveComp->bRunPhysicsWithNoController = true;
			MoveComp->SetMovementMode(MOVE_Walking);
			MoveComp->Velocity = FVector::ZeroVector;
		}
		Char->bUseControllerRotationYaw = false;
	}

	const FMoveAnyXCommandResult SetupStatus = SceneSetupEgoCmd({ActorName, NormalizedMode}, World);
	if (!SetupStatus.bSuccess)
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("spawned %s but setup failed: %s"),
			*Actor->GetName(), *SetupStatus.Message));
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("spawned %s at %.1f %.1f %.1f with %s"),
		*Actor->GetName(), SpawnLocation.X, SpawnLocation.Y, SpawnLocation.Z, *NormalizedMode));
}

static FMoveAnyXCommandResult SceneSpawnEgoAutoCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SceneSpawnEgoAuto <ClassNameOrPath> <ActorName> [fp|tp|fp+tp]"));

	const FString ClassSpec = Args[0];
	const FString ActorName = Args[1];
	const FString Mode = Args.Num() > 2 ? Args[2] : TEXT("fp+tp");
	return SceneSpawnEgoAutoInWorld(World, ClassSpec, ActorName, Mode);
}

static void OnScenePostLoadMapWithWorld(UWorld* LoadedWorld)
{
	if (!IsValid(LoadedWorld)) return;

	FPendingSceneEgo Request;
	{
		FScopeLock Lock(&PendingSceneEgoCS);
		if (!PendingSceneEgo.bPending)
		{
			return;
		}
		Request = PendingSceneEgo;
		PendingSceneEgo.bPending = false;
	}

	const FMoveAnyXCommandResult Status = SceneSpawnEgoAutoInWorld(
		LoadedWorld,
		Request.ClassSpec,
		Request.ActorName,
		Request.Mode);
	UE_LOG(LogTemp, Log, TEXT("SceneLoadWithEgo post-load setup: %s"), *Status.Message);
}

static FMoveAnyXCommandResult SceneLoadWithEgoCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SceneLoadWithEgo <Map> [ClassNameOrPath] [ActorName] [fp|tp|fp+tp]"));

	FString LevelName;
	FString Error;
	if (!ResolveMapPackageName(Args[0], LevelName, Error))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	const FString ClassSpec = Args.Num() > 1 ? Args[1] : TEXT("SMPLCharacter_C");
	const FString ActorName = Args.Num() > 2 ? Args[2] : TEXT("SMPLCharacter_C_1");
	const FString Mode = Args.Num() > 3 ? Args[3] : TEXT("fp+tp");

	{
		FScopeLock Lock(&PendingSceneEgoCS);
		PendingSceneEgo.bPending = true;
		PendingSceneEgo.ClassSpec = ClassSpec;
		PendingSceneEgo.ActorName = ActorName;
		PendingSceneEgo.Mode = Mode;
	}

	ClearAllEgoRuntimeState();
	UGameplayStatics::OpenLevel(World, FName(*LevelName), true);
	return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("opening_level %s pending_ego %s %s"),
		*LevelName, *ClassSpec, *ActorName));
}

static bool TraceWalkGround(UWorld* World, AActor* ActorToIgnore, const FVector& AnkleWorld, FHitResult& OutHit)
{
	const FVector Start = AnkleWorld + FVector(0.0f, 0.0f, 50.0f);
	const FVector End = AnkleWorld - FVector(0.0f, 0.0f, 180.0f);
	FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoWalkIKTrace), true);
	Params.bTraceComplex = true;
	Params.bReturnPhysicalMaterial = false;
	Params.AddIgnoredActor(ActorToIgnore);

	return World->LineTraceSingleByChannel(OutHit, Start, End, ECC_Visibility, Params)
		|| World->LineTraceSingleByChannel(OutHit, Start, End, ECC_WorldStatic, Params);
}

static constexpr float WalkPelvisOffsetCm = -10.f;

static void ApplyWalkIKVariables(UAnimInstance* Anim, bool bEnabled, const FVector& LeftOffset, bool bLeftHit, const FVector& RightOffset, bool bRightHit, float Weight = 1.f)
{
	bEnabled &= Weight > KINDA_SMALL_NUMBER;
	if (auto* Terrain = Cast<UEgoTerrainAnimInstance>(Anim))
	{
		Terrain->bWorldFootTargets = false;
	}
	FString Error;
	SetAnimBoolVariable(Anim, TEXT("enableFootIK"), bEnabled, Error);
	SetAnimFloatVariable(Anim, TEXT("footIKAlpha"), bEnabled ? Weight : 0.0f, Error);
	SetAnimVectorVariable(Anim, TEXT("pelvisIKOffset"), bEnabled ? FVector(0.0f, 0.0f, WalkPelvisOffsetCm * Weight) : FVector::ZeroVector, Error);
	SetAnimVectorVariable(Anim, TEXT("leftAnkleIKOffset"), bEnabled ? LeftOffset : FVector::ZeroVector, Error);
	SetAnimVectorVariable(Anim, TEXT("rightAnkleIKOffset"), bEnabled ? RightOffset : FVector::ZeroVector, Error);
	SetAnimFloatVariable(Anim, TEXT("leftFootIKAlpha"), bEnabled && bLeftHit ? Weight : 0.0f, Error);
	SetAnimFloatVariable(Anim, TEXT("rightFootIKAlpha"), bEnabled && bRightHit ? Weight : 0.0f, Error);
}

#include "EgoStairRuntime.inl"
#include "EgoStairTests.inl"

// Rigid shoes often bind both semantic foot roles to the same joint. Locate
// the ball of such a foot on its own skin, in the calibrated forward direction.
static FVector RigidForefootPivot(const USkeletalMesh& Asset, FName Ankle)
{
	const FReferenceSkeleton& Ref = Asset.GetRefSkeleton();
	const int32 AnkleIndex = Ref.FindBoneIndex(Ankle);
	if (AnkleIndex == INDEX_NONE) return FVector::ZeroVector;
	const FVector Forward = HumanoidRig::ResolveForward(Asset);
	const FTransform Rest = FAnimationRuntime::GetComponentSpaceTransformRefPose(Ref, AnkleIndex);
	TArray<FVector> Points;
	double Rear = BIG_NUMBER, Front = -BIG_NUMBER;
	for (const auto& Sample : NavigationFootLock::BuildSoleSamples(Asset, Ankle))
	{
		FVector Point = FVector::ZeroVector;
		for (const auto& Influence : Sample.Weights)
			Point += FAnimationRuntime::GetComponentSpaceTransformRefPose(Ref, Ref.FindBoneIndex(Influence.Bone))
				.TransformPosition(Influence.Local) * Influence.Weight;
		const double Along = FVector::DotProduct(Point, Forward);
		Rear = FMath::Min(Rear, Along);
		Front = FMath::Max(Front, Along);
		Points.Add(Point);
	}
	FVector Forefoot = FVector::ZeroVector;
	int32 Count = 0;
	for (const FVector& Point : Points)
		if (FVector::DotProduct(Point, Forward) >= FMath::Lerp(Rear, Front, .75))
		{
			Forefoot += Point;
			++Count;
		}
	return Count ? Rest.InverseTransformPosition(Forefoot / Count) : FVector::ZeroVector;
}

static void ResetStairFootState(FLocomotionIKState& State, bool bKeepGroundGoals = false)
{
	EgoStairs::Reset(State.CharacterName, bKeepGroundGoals);
	State.bReleasingGroundTurnSupport = false;
	State.LeftStairOffset = FVector::ZeroVector;
	State.RightStairOffset = FVector::ZeroVector;
	State.LeftStairAlpha = 0.0f;
	State.RightStairAlpha = 0.0f;
	State.PreviousLeftAnkleZ = 0.0f;
	State.PreviousRightAnkleZ = 0.0f;
	State.LeftLockedGroundZ = 0.0f;
	State.RightLockedGroundZ = 0.0f;
	State.bHasPreviousStairPose = false;
	State.bStairReferenceReady = false;
	State.bLeftStairPlanted = false;
	State.bRightStairPlanted = false;
}

static void UpdateLocomotionIK(UWorld* World, FLocomotionIKState& State, float DeltaSeconds)
{
	ACharacter* Character = Cast<ACharacter>(FindActorByName(World, State.CharacterName.ToString()));
	if (!IsValid(Character))
	{
		return;
	}

	USkeletalMeshComponent* Mesh = Character->GetMesh();
	if (!IsValid(Mesh))
	{
		Mesh = Character->FindComponentByClass<USkeletalMeshComponent>();
	}
	if (!IsValid(Mesh))
	{
		return;
	}

	UAnimInstance* Anim = Mesh->GetAnimInstance();
	if (!IsValid(Anim))
	{
		return;
	}

	int64 ActualMode = State.LocomotionMode;
	if (GetAnimIntegerVariable(Anim, TEXT("LocomotionMode"), ActualMode))
	{
		State.LocomotionMode = FMath::Clamp(static_cast<int32>(ActualMode), 0, 2);
	}
	if (State.LastEvaluatedLocomotionMode != State.LocomotionMode)
	{
		if (EgoStairs::Debug.GetValueOnGameThread() > 1)
			UE_LOG(LogTemp, Display, TEXT("STAIR_MODE_RESET frame=%llu world=%s type=%d actor=%s old=%d new=%d"),
				GFrameCounter, *World->GetPathName(), int32(World->WorldType), *Character->GetPathName(), State.LastEvaluatedLocomotionMode, State.LocomotionMode);
		ResetStairFootState(State);
		State.LastEvaluatedLocomotionMode = State.LocomotionMode;
	}

	if (State.LocomotionMode == 1)
	{
		EgoStairs::Ensure(Character, Mesh, State);
		return;
	}

	if (State.LocomotionMode != 0)
	{
		State.LeftWalkOffset = FVector::ZeroVector;
		State.RightWalkOffset = FVector::ZeroVector;
		ApplyWalkIKVariables(Anim, false, FVector::ZeroVector, false, FVector::ZeroVector, false);
		return;
	}

	const auto* Auto = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
	const float GroundWeight = Auto && Auto->Status.Enabled ? Auto->GroundIKWeight() : 1.f;
	auto ReleaseGroundSupport = [&]()
	{
		State.bReleasingGroundTurnSupport = false;
		for (auto& Foot : State.GroundFeet) Foot = FGroundFootSupport();
		EgoStairs::RestoreBlueprintGoalSpaces(State.CharacterName);
	};
	if (GroundWeight <= KINDA_SMALL_NUMBER)
	{
		// Airborne feet must not accumulate a large downward trace offset which
		// would be replayed when ground contact is restored after landing.
		State.LeftWalkOffset = FVector::ZeroVector;
		State.RightWalkOffset = FVector::ZeroVector;
		ReleaseGroundSupport();
		ApplyWalkIKVariables(Anim, false, FVector::ZeroVector, false, FVector::ZeroVector, false);
		return;
	}

	const int32 ClearanceMode = EgoStairs::SwingToeClearance.GetValueOnGameThread();
	static const FEgoStairSkeleton LegacyRig;
	const FEgoStairSkeleton& Rig = Auto ? Auto->GetStairSkeleton() : LegacyRig;
	const double SoleDepth = ClearanceMode >= 4 ? Rig.SoleDepthCm : 2.0;
	auto CalculateAnkleOffset = [&](FName BoneName, FName ToeName, FVector& OutOffset) -> bool
	{
		if (Mesh->GetBoneIndex(BoneName) == INDEX_NONE)
		{
			OutOffset = FVector::ZeroVector;
			return false;
		}

		const FVector AnkleWorld = Mesh->GetBoneLocation(BoneName, EBoneSpaces::WorldSpace);
		FHitResult Hit;
		if (!TraceWalkGround(World, Character, AnkleWorld, Hit) || Hit.ImpactNormal.Z < 0.7f)
		{
			OutOffset = FVector::ZeroVector;
			return false;
		}

		double TargetHeight = Hit.ImpactPoint.Z + State.WalkGroundOffset;
		if (ClearanceMode >= 3 && Mesh->GetBoneIndex(ToeName) != INDEX_NONE)
		{
			const FVector ToeOffset = Mesh->GetBoneLocation(ToeName, EBoneSpaces::WorldSpace) - AnkleWorld;
			// Probe the calibrated footprint with the evaluated foot pitch.
			const FVector ToeEnd = ToeOffset + ToeOffset.GetSafeNormal2D() * Rig.ForefootExtensionCm;
			for (int32 Sample = 0; Sample <= 4; ++Sample)
			{
				const FVector Point = AnkleWorld + ToeEnd * (.25f * Sample);
				FHitResult FootHit;
				if (TraceWalkGround(World, Character, Point, FootHit) && FootHit.ImpactNormal.Z >= .7f)
					TargetHeight = FMath::Max(TargetHeight, FootHit.ImpactPoint.Z + SoleDepth + AnkleWorld.Z - Point.Z);
			}
		}
		const FVector WorldOffset(0.0f, 0.0f, TargetHeight - AnkleWorld.Z);
		OutOffset = Mesh->GetComponentTransform().InverseTransformVector(WorldOffset);
		return true;
	};

	FVector LeftTargetOffset = FVector::ZeroVector;
	FVector RightTargetOffset = FVector::ZeroVector;
	const bool bLeftHit = CalculateAnkleOffset(Rig.Left.Ankle, Rig.Left.Toe, LeftTargetOffset);
	const bool bRightHit = CalculateAnkleOffset(Rig.Right.Ankle, Rig.Right.Toe, RightTargetOffset);
	const float Blend = State.WalkInterpSpeed <= 0.0f
		? 1.0f
		: 1.0f - FMath::Exp(-State.WalkInterpSpeed * DeltaSeconds);
	State.LeftWalkOffset = FMath::Lerp(State.LeftWalkOffset, LeftTargetOffset, Blend);
	State.RightWalkOffset = FMath::Lerp(State.RightWalkOffset, RightTargetOffset, Blend);
	UAnimSequence* Sequence = nullptr;
	float Time = 0.f, Rate = 1.f;
	const bool bSampled = Auto && UHumanoidLocomotionComponent::MotionSample(Anim, Sequence, Time, Rate);
	const bool bWalking = bSampled && Auto->IsGroundGait(Anim);
	const bool bTurning = bSampled && Auto->IsGroundTurnSample(Sequence);
	// The animation graph can be one update behind the navigation request.
	// Keep the last world goals across that gap and release their influence.
	State.bReleasingGroundTurnSupport = !bWalking && !bTurning && Auto &&
		Auto->CanReleaseGroundTurnSupport(State.bReleasingGroundTurnSupport) &&
		(State.bReleasingGroundTurnSupport || State.GroundFeet[0].Alpha > UE_SMALL_NUMBER ||
		 State.GroundFeet[1].Alpha > UE_SMALL_NUMBER);
	if ((bWalking || bTurning || State.bReleasingGroundTurnSupport) &&
		EgoStairs::BindWorldFootGoals(State.CharacterName, Anim, Rig))
	{
		USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
		if (bTurning && Asset && State.TurnFootMesh.Get() != Asset)
		{
			for (int32 Side = 0; Side < 2; ++Side)
				if (Rig.Leg(Side).Toe == Rig.Leg(Side).Ankle)
					State.RigidForefootLocal[Side] = RigidForefootPivot(*Asset, Rig.Leg(Side).Ankle);
			State.TurnFootMesh = Asset;
		}
		const bool bHits[2] = {bLeftHit, bRightHit};
		const FVector Offsets[2] = {State.LeftWalkOffset, State.RightWalkOffset};
		FVector Goals[2];
		for (int32 Side = 0; Side < 2; ++Side)
		{
			auto& Foot = State.GroundFeet[Side];
			const auto& Leg = Rig.Leg(Side);
			const FVector Ankle = Mesh->GetBoneLocation(Leg.Ankle);
			const bool bContact = (bWalking || bTurning) && bHits[Side] &&
				EgoStairs::GroundContact(State, Sequence, Rig, Side, Time);
			FVector PivotOffset = FVector::ZeroVector;
			if (bContact && bTurning)
				PivotOffset = Leg.Toe == Leg.Ankle
					? Mesh->GetSocketTransform(Leg.Ankle).TransformVector(State.RigidForefootLocal[Side])
					: Mesh->GetBoneLocation(Leg.Toe) - Ankle;
			Foot.UpdateContact(bContact, bTurning, Ankle, PivotOffset);
			if (bContact || bWalking)
			{
				Foot.WorldGoal.Z = Ankle.Z + Mesh->GetComponentTransform().TransformVector(Offsets[Side]).Z;
			}
			Goals[Side] = Foot.WorldGoal;
			const FVector Hip = Mesh->GetBoneLocation(Leg.Hip);
			const FVector Knee = Mesh->GetBoneLocation(Leg.Knee);
			const double Reach = FVector::Distance(Hip, Knee) + FVector::Distance(Knee, Ankle);
			const bool bReachable = FVector::DistSquared(Hip, Goals[Side]) <= FMath::Square(Reach);
			// Reaching a new contact or hitting the reach limit should not change
			// the leg from a world anchor to the source pose in one sample.
			// The turn swings around its planted forefoot. Preserve the foot
			// rotation and let the leg solver clamp reach at full extension.
			const float PlantSeconds = bTurning ? .07f : .16f;
			constexpr float ReleaseSeconds = .28f;
			const bool bHold = bContact && (bTurning || bReachable);
			Foot.Alpha = FMath::FInterpConstantTo(Foot.Alpha, bHold ? 1.f : 0.f,
				DeltaSeconds, 1.f / (bHold ? PlantSeconds : ReleaseSeconds));
		}

		FString Error;
		SetAnimBoolVariable(Anim, TEXT("enableFootIK"), true, Error);
		SetAnimFloatVariable(Anim, TEXT("footIKAlpha"), GroundWeight, Error);
		SetAnimVectorVariable(Anim, TEXT("pelvisIKOffset"), FVector(0, 0, WalkPelvisOffsetCm * GroundWeight), Error);
		SetAnimVectorVariable(Anim, TEXT("leftAnkleIKOffset"), Goals[0], Error);
		SetAnimVectorVariable(Anim, TEXT("rightAnkleIKOffset"), Goals[1], Error);
		SetAnimFloatVariable(Anim, TEXT("leftFootIKAlpha"), FMath::SmoothStep(0.f, 1.f, State.GroundFeet[0].Alpha), Error);
		SetAnimFloatVariable(Anim, TEXT("rightFootIKAlpha"), FMath::SmoothStep(0.f, 1.f, State.GroundFeet[1].Alpha), Error);
		return;
	}
	ReleaseGroundSupport();
	ApplyWalkIKVariables(Anim, true, State.LeftWalkOffset, bLeftHit, State.RightWalkOffset, bRightHit, GroundWeight);
}

/** Sustain walk velocity each tick (only for non-pathfinding e.g. forward/strafe). */
bool EgoLocomotion::SetMode(ACharacter* Character, int32 Mode, FString& Error, bool bKeepGroundGoals)
{
	if (!IsValid(Character) || !Character->GetMesh() || (Mode != 0 && Mode != 1))
	{ Error = TEXT("Requires a character and locomotion 0 or 1"); return false; }
	UAnimInstance* Anim = Character->GetMesh()->GetAnimInstance();
	if (!SetAnimIntegerVariable(Anim, TEXT("LocomotionMode"), Mode, Error)) return false;
	FScopeLock Lock(&LocomotionIKStatesCS);
	FLocomotionIKState* State = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& S) {
		return S.CharacterName == Character->GetFName(); });
	if (!State)
	{
		State = &LocomotionIKStates.Add_GetRef(FLocomotionIKState());
		State->CharacterName = Character->GetFName();
	}
	if (State->LastEvaluatedLocomotionMode != Mode)
	{
		ResetStairFootState(*State, bKeepGroundGoals);
		State->LastEvaluatedLocomotionMode = Mode;
	}
	State->LocomotionMode = Mode;
	if (Mode == 1) EgoStairs::Ensure(Character, Character->GetMesh(), *State);
	else if (!bKeepGroundGoals)
	{
		EgoStairs::RestoreBlueprintGoalSpaces(State->CharacterName);
		ApplyWalkIKVariables(Anim, true, State->LeftWalkOffset, true, State->RightWalkOffset, true);
	}
	return true;
}

bool EgoLocomotion::CrossStepComplete(ACharacter* Character, FVector Far, FVector Direction)
{
    const auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
    if (!Found || (*Found)->Character.Get() != Character) return false;
    const auto& E = **Found;
    for (const auto& Foot : E.Feet)
        if (!Foot.bInitialized || !Foot.bHasGoal || FVector::DotProduct(Foot.Anchor-Far,Direction) <
            E.Settings.FootHalfLength + E.Settings.EdgeMargin - E.Settings.SampleSpacing) return false;
    return true;
}

bool EgoLocomotion::StairReadyToExit(ACharacter* Character)
{
    auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
    if (!Found || (*Found)->Character.Get() != Character) return false;
    EgoStairs::FExecutor& E = **Found;
    const auto* Movement = Character->GetCharacterMovement();
    if (!Movement || !Movement->CurrentFloor.IsWalkableFloor()) return false;
    const float FloorZ = Movement->CurrentFloor.HitResult.ImpactPoint.Z;
    // The caller has classified the forward corridor as flat. Confirm that
    // the body is on that landing; do not require any additional stair steps,
    // rear-capsule clearance or a second footfall on the same plane.
    const FVector Center = Character->GetActorLocation();
    for (const FVector Point : {Center, Center + E.Heading() * 30.f})
    {
        const EgoStairs::FSurface Ground = E.Trace(Point, FloorZ);
        if (!Ground.bValid || FMath::Abs(Ground.Point.Z - FloorZ) > 3.f) return false;
    }
    int32 Support = E.ContactFrame[1] > E.ContactFrame[0] ? 1 : 0;
    if (E.Feet[0].bPlanted != E.Feet[1].bPlanted) Support = E.Feet[1].bPlanted ? 1 : 0;
    for (const EgoStairs::FFoot& Foot : E.Feet)
        if (!Foot.bInitialized || !Foot.bHasGoal) return false;
    E.ExitSupport = Support;
    E.bExitLandingReady = true;
    for (int32 I = 0; I < 2; ++I) E.ExitStartGoals[I] = E.Feet[I].Goal;
    UE_LOG(LogTemp, Display, TEXT("[StairExit] immediate landing support=%s floor=%.2f body=%s"),
        Support == 0 ? TEXT("left") : TEXT("right"), FloorZ, *Center.ToCompactString());
    return true;
}

bool EgoLocomotion::AlignStairExit(ACharacter* Character, UAnimSequence* Walk, float& Time)
{
    auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
    return Found && (*Found)->Character.Get() == Character && (*Found)->AlignExit(Walk, Time);
}

bool EgoLocomotion::StairExitComplete(ACharacter* Character)
{
    const auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
    return !Found || ((*Found)->Character.Get() == Character && (*Found)->bExitComplete);
}

bool EgoLocomotion::CanTurnOnStairs(ACharacter* Character)
{
    const auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
    return Found && (*Found)->Character.Get() == Character && (*Found)->Reference.IsValid() &&
        (*Found)->Feet[0].bHasGoal && (*Found)->Feet[1].bHasGoal;
}

static TAutoConsoleVariable<int32> MeasureGroundSoles(TEXT("ego.Locomotion.MeasureGroundSoles"), 0,
    TEXT("Read rendered sole sample clearance in GetLocomotionStatus."));

void EgoLocomotion::ReadGroundContactWeights(const ACharacter& Character, float (&Weights)[2])
{
    const auto* State = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& S) {
        return S.CharacterName == Character.GetFName();
    });
    for (int32 Side = 0; Side < 2; ++Side)
        Weights[Side] = State ? FMath::SmoothStep(0.55f, 1.f, State->GroundFeet[Side].Alpha) : 0.f;
}

static void ReadGroundSoles(ACharacter& Character, FLocomotionIKState& State, FHumanoidLocomotionStatus& Status)
{
    if (!MeasureGroundSoles.GetValueOnGameThread()) return;
    auto* Mesh = Character.GetMesh();
    const auto* Auto = Character.FindComponentByClass<UHumanoidLocomotionComponent>();
    const auto* Move = Character.GetCharacterMovement();
    auto* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
    if (!Asset || !Auto || !Auto->UsesGroundSoleClearance(Mesh->GetAnimInstance()) ||
        !Move || !Move->IsMovingOnGround() || !Move->CurrentFloor.IsWalkableFloor()) return;
    if (State.MeasuredSoleAsset.Get() != Asset)
    {
        State.MeasuredSoleAsset = Asset;
        for (int32 Side = 0; Side < 2; ++Side)
            State.MeasuredSoles[Side] = NavigationFootLock::BuildSoleSamples(*Asset, Auto->GetStairSkeleton().Leg(Side).Ankle);
    }
    Mesh->HandleExistingParallelEvaluationTask(true, true);
    TMap<FName, FTransform> BoneWorld;
    for (const auto& Sole : State.MeasuredSoles)
    {
        TOptional<double> Clearance;
        for (const auto& Sample : Sole)
        {
            FVector Point = FVector::ZeroVector;
            for (const auto& Influence : Sample.Weights)
            {
                auto* Transform = BoneWorld.Find(Influence.Bone);
                if (!Transform)
                    Transform = &BoneWorld.Add(Influence.Bone, Mesh->GetSocketTransform(Influence.Bone, RTS_World));
                Point += Transform->TransformPosition(Influence.Local) * Influence.Weight;
            }
            FHitResult Floor;
            if (!TraceWalkGround(Character.GetWorld(), &Character, Point, Floor) ||
                Floor.ImpactNormal.Z < Move->GetWalkableFloorZ()) continue;
            const double Height = Point.Z - Floor.ImpactPoint.Z;
            if (!Clearance || Height < Clearance.GetValue()) Clearance = Height;
        }
        if (!Clearance)
        {
            Status.GroundSoleClearanceCm.Reset();
            return;
        }
        Status.GroundSoleClearanceCm.Add(float(Clearance.GetValue()));
    }
}

void EgoLocomotion::ReadSupport(ACharacter* Character, FHumanoidLocomotionStatus& Status)
{
	if (Status.Mode == 0 && Character)
	{
		auto* State = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& S) {
			return S.CharacterName == Character->GetFName();
		});
		if (State)
		{
			Status.LeftPlanted = State->GroundFeet[0].bContact && State->GroundFeet[0].Alpha >= .99f;
			Status.RightPlanted = State->GroundFeet[1].bContact && State->GroundFeet[1].Alpha >= .99f;
			// The public goals describe the ankle effectors, even when the
			// support point on the rotating shoe is its forefoot.
			Status.LeftGoal = State->GroundFeet[0].bForefootAnchor ? State->GroundFeet[0].WorldGoal : State->GroundFeet[0].Anchor;
			Status.RightGoal = State->GroundFeet[1].bForefootAnchor ? State->GroundFeet[1].WorldGoal : State->GroundFeet[1].Anchor;
			ReadGroundSoles(*Character, *State, Status);
		}
		return;
	}
	const auto* Found = Character ? EgoStairs::Executors.Find(Character->GetFName()) : nullptr;
	if (!Found || (*Found)->Character.Get() != Character) return;
	EgoStairs::FExecutor& E = **Found;
	E.ObservePose();
	Status.LeftPlanted = E.Feet[0].bPlanted;
	Status.RightPlanted = E.Feet[1].bPlanted;
	Status.PelvisOffset = E.Pelvis;
    Status.AnchorError = E.AnchorError;
    Status.LeftGoal = E.Feet[0].Goal;
    Status.RightGoal = E.Feet[1].Goal;
	Status.MaxAnchorError = E.MaxAnchorError;
}

static void OnWorldPostActorTick(UWorld* World, ELevelTick TickType, float DeltaSeconds)
{
	EgoStairs::ReleaseRetired(World);
	// Debug: Check character velocity even without walk state
	static AActor* LastDebugChar = nullptr;
	ACharacter* DebugChar = Cast<ACharacter>(FindActorByName(World, TEXT("DefaultCharacter_C_1")));
	if (IsValid(DebugChar) && IsValid(DebugChar->GetCharacterMovement()))
	{
		static int64 DebugCounter = 0;
		if ((DebugCounter++ % 90) == 0)
		{
			UCharacterMovementComponent* MC = DebugChar->GetCharacterMovement();
			UE_LOG(LogTemp, Warning, TEXT("AnimDebug: Vel=(%.1f,%.1f,%.1f)|%.1f Speed=%.1f Mode=%d"),
				MC->Velocity.X, MC->Velocity.Y, MC->Velocity.Z,
				MC->Velocity.Size(), MC->Velocity.Size(),
				(int32)MC->MovementMode);
		}
	}

	// ── Apply persistent turn (yaw) ───────────────────────────
	{
		FScopeLock TLock(&TurnStatesCS);
		for (const FTurnState& T : TurnStates)
		{
			ACharacter* Char = Cast<ACharacter>(FindActorByName(World, T.CharacterName.ToString()));
			if (!IsValid(Char)) continue;
			FRotator R = Char->GetActorRotation();
			R.Yaw += T.YawVel * DeltaSeconds;
			Char->SetActorRotation(R);
		}
	}

	// Apply persistent head control before the walk-state early return.
	{
		FScopeLock HLock(&HeadStatesCS);
		for (FHeadControlState& H : HeadStates)
		{
			AActor* Actor = FindActorByName(World, H.CharacterName.ToString());
			if (!IsValid(Actor)) continue;

			if (H.bSmooth && H.Speed > 0.0f)
			{
				H.Current.X = FMath::FInterpConstantTo(H.Current.X, H.Target.X, DeltaSeconds, H.Speed);
				H.Current.Y = FMath::FInterpConstantTo(H.Current.Y, H.Target.Y, DeltaSeconds, H.Speed);
				H.Current.Z = FMath::FInterpConstantTo(H.Current.Z, H.Target.Z, DeltaSeconds, H.Speed);
			}
			else
			{
				H.Current = H.Target;
			}

			FString Error;
			ApplyHeadAnglesToActor(Actor, H.Current, Error);
		}
	}

	{
		FScopeLock IKLock(&LocomotionIKStatesCS);
		for (FLocomotionIKState& IKState : LocomotionIKStates)
		{
			UpdateLocomotionIK(World, IKState, DeltaSeconds);
		}
	}

	FScopeLock Lock(&WalkStatesCS);
	if (WalkStates.IsEmpty()) return;

	for (FWalkState& State : WalkStates)
	{
		ACharacter* Char = Cast<ACharacter>(FindActorByName(World, State.CharacterName.ToString()));
		if (!IsValid(Char)) continue;

		UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement();
		if (!IsValid(MoveComp)) continue;

		MoveComp->MaxWalkSpeed = EgoStairs::LimitSpeed(Char, State.WalkSpeed);
		MoveComp->MaxAcceleration = State.WalkSpeed * 4.0f;
		MoveComp->bRunPhysicsWithNoController = true;
		// Only auto-orient to movement when moving forward. When backing up (ForwardVal<0),
		// keep the character's facing (set by A/D turn) so S truly moves backward instead of
		// the auto-orientation flipping the character 180° and walking it forward.
		MoveComp->bOrientRotationToMovement = (State.ForwardVal > 0.0f);
		MoveComp->RotationRate = FRotator(0.0f, 180.0f, 0.0f);
		MoveComp->SetMovementMode(MOVE_Walking);
		Char->bUseControllerRotationYaw = false;

		FVector CurLoc = Char->GetActorLocation();

		// --- Periodic re-path to FinalDestination ---
		State.TicksSinceLastRePath++;
		if (State.RePathInterval > 0 && State.TicksSinceLastRePath >= State.RePathInterval &&
			!State.FinalDestination.IsZero() && (State.FinalDestination - CurLoc).Size2D() > 200.0f)
		{
			State.TicksSinceLastRePath = 0;
			UNavigationSystemV1* NavSys = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
			if (IsValid(NavSys))
			{
				FPathFindingQuery Query;
				Query.StartLocation = CurLoc;
				Query.EndLocation = State.FinalDestination;
				Query.NavData = NavSys->GetDefaultNavDataInstance();
				Query.SetAllowPartialPaths(true);
				FPathFindingResult Result = NavSys->FindPathSync(Query);
				if (Result.IsSuccessful() && Result.Path.IsValid() && Result.Path->GetPathPoints().Num() > 1)
				{
					State.PathPoints.Reset();
					for (const FNavPathPoint& Pt : Result.Path->GetPathPoints())
						State.PathPoints.Add(Pt.Location);
					State.CurrentPathIdx = 1;
				}
			}
		}

		// --- Follow waypoints ---
		FVector Dir;
		if (State.PathPoints.Num() > 0 && State.CurrentPathIdx < State.PathPoints.Num())
		{
			FVector Target = State.PathPoints[State.CurrentPathIdx];
			Dir = (Target - CurLoc).GetSafeNormal2D();
			float DistToWp = (Target - CurLoc).Size2D();

			if (DistToWp < 100.0f)
			{
				State.CurrentPathIdx++;
				if (State.CurrentPathIdx >= State.PathPoints.Num())
				{
					// Path ended
					if (!State.FinalDestination.IsZero() && (State.FinalDestination - CurLoc).Size2D() < 200.0f)
					{
						UE_LOG(LogTemp, Log, TEXT("EgoMoveTo: %s reached destination"), *State.CharacterName.ToString());
						WalkStates.RemoveAt(0);
						continue;
					}
					State.PathPoints.Empty();
					Dir = Char->GetActorForwardVector();
				}
				else
				{
					Target = State.PathPoints[State.CurrentPathIdx];
					Dir = (Target - CurLoc).GetSafeNormal2D();
				}
			}
		}
		else
		{
			Dir = Char->GetActorForwardVector();
		}

		Char->AddMovementInput(Dir, 1.0f, true);

		// Debug
		static int64 DebugCounter = 0;
		if ((DebugCounter++ % 90) == 0)
		{
			UE_LOG(LogTemp, Warning, TEXT("AnimDebug: Char=%s Vel=(%.1f,%.1f) Spd=%.1f wp=%d/%d"),
				*State.CharacterName.ToString(),
				MoveComp->Velocity.X, MoveComp->Velocity.Y,
				MoveComp->Velocity.Size(),
				State.CurrentPathIdx, State.PathPoints.Num());
		}
	}
}

// ── WalkEgo (IConsoleManager) ──────────────────────────────────
static void WalkEgo(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 2 || !IsValid(World)) return;

	FString CharName = Args[0];
	float ForwardVal = FCString::Atof(*Args[1]);
	float RightVal   = Args.Num() > 2 ? FCString::Atof(*Args[2]) : 0.0f;
	float WalkSpeed  = Args.Num() > 3 ? FCString::Atof(*Args[3]) : 600.0f;

	FScopeLock Lock(&WalkStatesCS);
	ClearWalkStateFor(CharName);

	if (ForwardVal == 0.0f && RightVal == 0.0f)
	{
		ACharacter* Char = Cast<ACharacter>(FindActorByName(World, CharName));
		if (IsValid(Char) && IsValid(Char->GetCharacterMovement()))
			Char->GetCharacterMovement()->Velocity = FVector::ZeroVector;
		return;
	}

	WalkStates.Add({*CharName, ForwardVal, RightVal, WalkSpeed});
}

// ── EgoWalk (console command) ────────────────────────────
static FMoveAnyXCommandResult EgoWalkCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoWalk <CharacterName> <Forward> [Right] [MaxWalkSpeed]"));

	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));

	FString CharName = Args[0];
	float ForwardVal = FCString::Atof(*Args[1]);
	float RightVal   = Args.Num() > 2 ? FCString::Atof(*Args[2]) : 0.0f;
	float WalkSpeed  = Args.Num() > 3 ? FCString::Atof(*Args[3]) : 600.0f;

	ACharacter* Char = Cast<ACharacter>(FindActorByName(World, CharName));
	if (!IsValid(Char))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character '%s' not found"), *CharName));

	UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement();
	if (!IsValid(MoveComp))
		return FMoveAnyXCommandResult::Error(TEXT("No movement component"));

	MoveComp->MaxWalkSpeed = WalkSpeed;
	MoveComp->bRunPhysicsWithNoController = true;
	MoveComp->MaxAcceleration = WalkSpeed * 8.0f;
	MoveComp->SetMovementMode(MOVE_Walking);

	FVector Dir = FVector::ZeroVector;
	if (ForwardVal != 0.0f) Dir += Char->GetActorForwardVector() * ForwardVal;
	if (RightVal != 0.0f)   Dir += Char->GetActorRightVector() * RightVal;
	Dir.Normalize();
	Char->AddMovementInput(Dir, 1.0f, true);

	{
		FScopeLock Lock(&WalkStatesCS);
		ClearWalkStateFor(CharName);
		if (ForwardVal != 0.0f || RightVal != 0.0f)
			WalkStates.Add({*CharName, ForwardVal, RightVal, WalkSpeed});
	}

	return FMoveAnyXCommandResult::OK();
}

// ── EgoTurn (console command) ────────────────────────────
// Rotate the character's yaw continuously (deg/sec). Positive = right, negative = left.
static FMoveAnyXCommandResult EgoTurnCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoTurn <CharacterName> <YawVelocity>"));

	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));

	FString CharName = Args[0];
	float YawVel = FCString::Atof(*Args[1]);

	ACharacter* Char = Cast<ACharacter>(FindActorByName(World, CharName));
	if (!IsValid(Char))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character '%s' not found"), *CharName));

	{
		FScopeLock TLock(&TurnStatesCS);
		TurnStates.RemoveAll([&](const FTurnState& T) { return T.CharacterName == *CharName; });
		if (FMath::Abs(YawVel) > 0.1f)
			TurnStates.Add({ *CharName, YawVel });
	}
	return FMoveAnyXCommandResult::OK();
}

// ── SpawnEgoCamera ────────────────────────────────────────────
// Set head target angles on the character's AnimBP variables.
// Usage:
//   MoveAnyX.EgoHeadSet <CharacterName> <Pitch> <Yaw> <Roll> [SpeedDegPerSec]
// Without speed, the head snaps immediately. With speed, it moves at a constant angular speed.
static FMoveAnyXCommandResult EgoHeadSetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 4)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoHeadSet <CharacterName> <Pitch> <Yaw> <Roll> [SpeedDegPerSec]"));

	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));

	const FString CharName = Args[0];
	const FVector Target = ClampHeadAngles(FVector(
		FCString::Atof(*Args[1]),
		FCString::Atof(*Args[2]),
		FCString::Atof(*Args[3])));
	const float Speed = Args.Num() > 4 ? FMath::Max(0.0f, FCString::Atof(*Args[4])) : 0.0f;
	const bool bSmooth = Speed > 0.0f;

	AActor* Actor = FindActorByName(World, CharName);
	if (!IsValid(Actor))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character '%s' not found"), *CharName));

	FString Error;
	UAnimInstance* Anim = GetAnimInstanceForActor(Actor, Error);
	if (!IsValid(Anim))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}
	if (!ValidateHeadAnimVariables(Anim, Error))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	FVector Current = ReadHeadAnglesFromActor(Actor);

	{
		FScopeLock HLock(&HeadStatesCS);
		FHeadControlState* Existing = HeadStates.FindByPredicate([&](const FHeadControlState& H) {
			return H.CharacterName == *CharName;
		});
		if (Existing != nullptr)
		{
			Current = Existing->Current;
			Existing->Target = Target;
			Existing->Speed = Speed;
			Existing->bSmooth = bSmooth;
			if (!bSmooth)
			{
				Existing->Current = Target;
			}
		}
		else
		{
			HeadStates.Add({ *CharName, bSmooth ? Current : Target, Target, Speed, bSmooth });
		}
	}

	if (!bSmooth)
	{
		if (!ApplyHeadAnglesToActor(Actor, Target, Error))
		{
			return FMoveAnyXCommandResult::Error(Error);
		}
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("head current %.3f %.3f %.3f target %.3f %.3f %.3f speed %.3f"),
		Current.X, Current.Y, Current.Z,
		Target.X, Target.Y, Target.Z,
		Speed));
}

static FMoveAnyXCommandResult EgoHeadGetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoHeadGet <CharacterName>"));

	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));

	const FString CharName = Args[0];
	AActor* Actor = FindActorByName(World, CharName);
	if (!IsValid(Actor))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character '%s' not found"), *CharName));

	FString Error;
	UAnimInstance* Anim = GetAnimInstanceForActor(Actor, Error);
	if (!IsValid(Anim))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}
	if (!ValidateHeadAnimVariables(Anim, Error))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	FVector Current = ReadHeadAnglesFromActor(Actor);
	FVector Target = Current;
	float Speed = 0.0f;

	{
		FScopeLock HLock(&HeadStatesCS);
		const FHeadControlState* Existing = HeadStates.FindByPredicate([&](const FHeadControlState& H) {
			return H.CharacterName == *CharName;
		});
		if (Existing != nullptr)
		{
			Current = Existing->Current;
			Target = Existing->Target;
			Speed = Existing->Speed;
		}
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("current %.3f %.3f %.3f target %.3f %.3f %.3f speed %.3f"),
		Current.X, Current.Y, Current.Z,
		Target.X, Target.Y, Target.Z,
		Speed));
}

static void SpawnEgoCamera(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1 || !IsValid(World)) return;

	FString EgoName = Args[0];
	float OffsetX = Args.Num() > 1 ? FCString::Atof(*Args[1]) : 0.0f;
	float OffsetY = Args.Num() > 2 ? FCString::Atof(*Args[2]) : 0.0f;
	float OffsetZ = Args.Num() > 3 ? FCString::Atof(*Args[3]) : 160.0f;
	float Pitch   = Args.Num() > 4 ? FCString::Atof(*Args[4]) : 0.0f;
	float Yaw     = Args.Num() > 5 ? FCString::Atof(*Args[5]) : 0.0f;
	float Roll    = Args.Num() > 6 ? FCString::Atof(*Args[6]) : 0.0f;
	FString Label = Args.Num() > 7 ? Args[7] : TEXT("");

	AActor* EgoActor = FindActorByName(World, EgoName);
	if (!IsValid(EgoActor)) { UE_LOG(LogTemp, Error, TEXT("SpawnEgoCamera: actor '%s' not found"), *EgoName); return; }

	FActorSpawnParameters SP;
	SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
	AEgoCameraActor* Cam = World->SpawnActor<AEgoCameraActor>(EgoActor->GetActorLocation(), FRotator::ZeroRotator, SP);
	if (IsValid(Cam))
	{
		Cam->CameraLabel = Label;
		Cam->AttachToEgoActor(EgoActor, OffsetX, OffsetY, OffsetZ, Pitch, Yaw, Roll);
	}
}

static void SpawnEgoCameraScene(const TArray<FString>& Args, UWorld* World)
{
	static const TMap<FString, FString> Presets = {
		{TEXT("fp"),    TEXT("0_0_160_0_0_0")},
		{TEXT("tp"),    TEXT("-300_0_200_-15_0_0")},
		{TEXT("chest"), TEXT("0_0_120_0_0_0")},
	};
	if (Args.Num() < 2 || !IsValid(World)) return;

	FString ActorName = Args[0], Encoded = Args[1];
	FString Raw = Presets.Contains(Encoded) ? Presets[Encoded] : Encoded;
	TArray<FString> Parts; Raw.ParseIntoArray(Parts, TEXT("_"));
	auto Pf = [&](int Idx, float F) { return Parts.IsValidIndex(Idx) ? FCString::Atof(*Parts[Idx]) : F; };
	float X = Pf(0,0), Y = Pf(1,0), Z = Pf(2,160), P = Pf(3,0), Yw = Pf(4,0), R = Pf(5,0);

	AActor* Actor = FindActorByName(World, ActorName);
	if (!IsValid(Actor)) return;
	FActorSpawnParameters SP; SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
	if (auto* Cam = World->SpawnActor<AEgoCameraActor>(Actor->GetActorLocation(), FRotator::ZeroRotator, SP))
	{
		Cam->CameraLabel = FString::Printf(TEXT("%s_%s"), *ActorName, *Encoded);
		Cam->AttachToEgoActor(Actor, X, Y, Z, P, Yw, R);
	}
}

// Spawn a live view camera attached to a named BONE (e.g. head) so it follows the
// bone's position + pitch/bob/yaw, corrected for the SMPL axis. Usage:
//   SpawnBoneCam <ActorName> <BoneName> <Label> [offsetX offsetY offsetZ]
static void SpawnBoneCam(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 3 || !IsValid(World)) return;

	FString ActorName = Args[0], BoneName = Args[1], Label = Args[2];
	float Ox = Args.Num() > 3 ? FCString::Atof(*Args[3]) : 0.0f;
	float Oy = Args.Num() > 4 ? FCString::Atof(*Args[4]) : 0.0f;
	float Oz = Args.Num() > 5 ? FCString::Atof(*Args[5]) : 0.0f;

	AActor* Actor = FindActorByName(World, ActorName);
	if (!IsValid(Actor)) { UE_LOG(LogTemp, Error, TEXT("SpawnBoneCam: actor '%s' not found"), *ActorName); return; }

	FActorSpawnParameters SP; SP.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
	if (AEgoCameraActor* Cam = World->SpawnActor<AEgoCameraActor>(Actor->GetActorLocation(), FRotator::ZeroRotator, SP))
	{
		Cam->CameraLabel = Label;
		Cam->AttachToEgoBone(Actor, BoneName, Ox, Oy, Oz);
	}
}

static void EgoListCameras(const TArray<FString>&, UWorld* World)
{
	int32 N = 0;
	for (TActorIterator<AEgoCameraActor> It(World); It; ++It)
	{
		auto* P = It->GetAttachParentActor();
		UE_LOG(LogTemp, Display, TEXT("  [%d] %s '%s'"), N++, *It->GetName(), *It->CameraLabel);
	}
	if (!N) UE_LOG(LogTemp, Display, TEXT("  (none)"));
}

static void EgoDestroyCamera(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1) return;
	for (TActorIterator<AEgoCameraActor> It(World); It; ++It)
		if ((*It)->CameraLabel == Args[0]) { (*It)->Destroy(); return; }
}

static void EgoDestroyAllCameras(const TArray<FString>&, UWorld* World)
{
	for (TActorIterator<AEgoCameraActor> It(World); It; ++It) (*It)->Destroy();
}

// ── EgoTeleportHome ────────────────────────────────────────────
static void EgoTeleportHome(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1 || !IsValid(World)) return;

	float X = -12250.0f, Y = -5050.0f, Z = -86.0f;
	float Yaw = 0.0f;

	if (Args.Num() > 1) X = FCString::Atof(*Args[1]);
	if (Args.Num() > 2) Y = FCString::Atof(*Args[2]);
	if (Args.Num() > 3) Z = FCString::Atof(*Args[3]);
	if (Args.Num() > 4) Yaw = FCString::Atof(*Args[4]);

	ACharacter* Char = Cast<ACharacter>(FindActorByName(World, Args[0]));
	if (!IsValid(Char)) return;

	{
		FScopeLock Lock(&WalkStatesCS);
		WalkStates.RemoveAll([&](const FWalkState& S) { return S.CharacterName == *Args[0]; });
	}

	if (auto* MC = Char->GetCharacterMovement())
	{
		MC->Velocity = FVector::ZeroVector;
	}

	Char->SetActorLocation(FVector(X, Y, Z), false, nullptr, ETeleportType::TeleportPhysics);
	Char->SetActorRotation(FRotator(0.0f, Yaw, 0.0f));

	UE_LOG(LogTemp, Log, TEXT("EgoTeleportHome: %s -> (%.0f, %.0f, %.0f) yaw=%.0f"),
		*Args[0], X, Y, Z, Yaw);
}

// ── EgoMoveTo (console command) ──────────────────────────
// Uses UE's native AIController::MoveToLocation for full navmesh
// pathfinding, corridor smoothing, avoidance, and auto-repath.
static FMoveAnyXCommandResult EgoMoveToCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 3)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoMoveTo <CharName> <X> <Y> [WalkSpeed]"));

	FString CharName = Args[0];
	float DestX = FCString::Atof(*Args[1]);
	float DestY = FCString::Atof(*Args[2]);
	float WalkSpeed = Args.Num() > 3 ? FCString::Atof(*Args[3]) : 600.0f;

	ACharacter* Char = Cast<ACharacter>(FindActorByName(World, CharName));
	if (!IsValid(Char))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character %s not found"), *CharName));

	// Stop any self-driven walk state that might interfere.
	ClearWalkStateFor(CharName);

	// Configure movement — smooth rotation via CMC, not controller
	UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement();
	if (IsValid(MoveComp))
	{
		MoveComp->MaxWalkSpeed = WalkSpeed;
		MoveComp->MaxAcceleration = WalkSpeed * 8.0f;
		MoveComp->bRunPhysicsWithNoController = true;
		MoveComp->SetMovementMode(MOVE_Walking);
		MoveComp->bOrientRotationToMovement = true;   // smooth turn while moving
		MoveComp->RotationRate = FRotator(0.0f, 180.0f, 0.0f);
	}
	Char->bUseControllerRotationYaw = false;

	// Get or spawn AI controller (needed for PathFollowingComponent / avoidance)
	AAIController* AICtrl = Cast<AAIController>(Char->GetController());
	if (!IsValid(AICtrl))
	{
		AICtrl = World->SpawnActor<AAIController>();
		if (IsValid(AICtrl))
		{
			AICtrl->Possess(Char);
			AICtrl->SetActorTickEnabled(true);
			AICtrl->PrimaryActorTick.bCanEverTick = true;
		}
	}

	if (!IsValid(AICtrl))
		return FMoveAnyXCommandResult::Error(TEXT("Failed to create AIController"));

	// UE native MoveToLocation — pathfinding + corridor + avoidance + repath
	UNavigationSystemV1* NavSys = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
	if (!IsValid(NavSys))
	{
		return FMoveAnyXCommandResult::Error(TEXT("No navigation system"));
	}

	const FVector CharLoc = Char->GetActorLocation();
	FNavLocation ProjectedStart;
	FNavLocation ProjectedDest;
	const FVector QueryExtent(500.0f, 500.0f, 1000.0f);
	const bool bStartOnNav = NavSys->ProjectPointToNavigation(CharLoc, ProjectedStart, QueryExtent);
	const bool bDestOnNav = NavSys->ProjectPointToNavigation(FVector(DestX, DestY, CharLoc.Z), ProjectedDest, QueryExtent);
	if (!bStartOnNav)
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("start_not_on_navmesh %.1f %.1f %.1f"),
			CharLoc.X, CharLoc.Y, CharLoc.Z));
	}
	if (!bDestOnNav)
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("dest_not_on_navmesh %.1f %.1f"),
			DestX, DestY));
	}

	AICtrl->StopMovement();

	UPathFollowingComponent* PathComp = AICtrl->GetPathFollowingComponent();
	if (!IsValid(PathComp))
	{
		return FMoveAnyXCommandResult::Error(TEXT("no_path_following_component"));
	}
	PathComp->UpdateCachedComponents();
	if (!PathComp->IsPathFollowingAllowed())
	{
		const UCharacterMovementComponent* ConstMoveComp = Char->GetCharacterMovement();
		const FString MoveName = ConstMoveComp ? ConstMoveComp->GetMovementName() : TEXT("None");
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("path_following_not_allowed mode=%s falling=%d rootmotion=%d"),
			*MoveName,
			(ConstMoveComp && ConstMoveComp->IsFalling()) ? 1 : 0,
			(ConstMoveComp && ConstMoveComp->HasAnimRootMotion()) ? 1 : 0));
	}

	const EPathFollowingRequestResult::Type MoveResult = AICtrl->MoveToLocation(
		ProjectedDest.Location,
		15.0f,
		false,
		true,
		true,
		false,
		nullptr,
		true);

	UE_LOG(LogTemp, Log, TEXT("EgoMoveTo %s -> raw(%.0f, %.0f) nav(%.1f, %.1f, %.1f): AI-nav speed=%.0f result=%d"),
		*CharName, DestX, DestY,
		ProjectedDest.Location.X, ProjectedDest.Location.Y, ProjectedDest.Location.Z,
		WalkSpeed, static_cast<int32>(MoveResult));

	if (MoveResult == EPathFollowingRequestResult::RequestSuccessful)
	{
		return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("pathfinding_started %.1f %.1f %.1f"),
			ProjectedDest.Location.X, ProjectedDest.Location.Y, ProjectedDest.Location.Z));
	}
	if (MoveResult == EPathFollowingRequestResult::AlreadyAtGoal)
	{
		return FMoveAnyXCommandResult::OK(TEXT("already_at_goal"));
	}
	return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("pathfinding_failed result=%d"),
		static_cast<int32>(MoveResult)));
}

static FMoveAnyXCommandResult EgoLocomotionCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 2)
	{
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoLocomotion <CharacterName> <0|1|2>"));
	}

	const FString CharName = Args[0];
	const int32 Mode = FMath::Clamp(FCString::Atoi(*Args[1]), 0, 2);

	AActor* Actor = FindActorByName(World, CharName);
	if (!IsValid(Actor))
	{
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("Character '%s' not found"), *CharName));
	}

	FString Error;
	UAnimInstance* Anim = GetAnimInstanceForActor(Actor, Error);
	if (!IsValid(Anim))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	if (!SetAnimIntegerVariable(Anim, TEXT("LocomotionMode"), Mode, Error))
	{
		return FMoveAnyXCommandResult::Error(Error);
	}

	{
		FScopeLock Lock(&LocomotionIKStatesCS);
		FLocomotionIKState* IKState = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& State) {
			return State.CharacterName == *CharName;
		});
		if (IKState == nullptr)
		{
			IKState = &LocomotionIKStates.Add_GetRef(FLocomotionIKState());
			IKState->CharacterName = *CharName;
		}
		IKState->LocomotionMode = Mode;
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("locomotion %s %d"), *CharName, Mode));
}

static FMoveAnyXCommandResult EgoWalkIKSetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 3)
	{
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoWalkIKSet <CharacterName> <GroundOffset> <InterpSpeed>"));
	}

	const FString CharName = Args[0];
	const float GroundOffset = FCString::Atof(*Args[1]);
	const float InterpSpeed = FMath::Max(0.0f, FCString::Atof(*Args[2]));

	FScopeLock Lock(&LocomotionIKStatesCS);
	FLocomotionIKState* IKState = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& State) {
		return State.CharacterName == *CharName;
	});
	if (IKState == nullptr)
	{
		IKState = &LocomotionIKStates.Add_GetRef(FLocomotionIKState());
		IKState->CharacterName = *CharName;
	}

	IKState->WalkGroundOffset = GroundOffset;
	IKState->WalkInterpSpeed = InterpSpeed;
	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("walkik ground_offset %.3f interp_speed %.3f pelvis_z -10.000"),
		IKState->WalkGroundOffset,
		IKState->WalkInterpSpeed));
}

static FMoveAnyXCommandResult EgoWalkIKGetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1)
	{
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoWalkIKGet <CharacterName>"));
	}

	const FString CharName = Args[0];
	FScopeLock Lock(&LocomotionIKStatesCS);
	const FLocomotionIKState* IKState = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& State) {
		return State.CharacterName == *CharName;
	});
	if (IKState == nullptr)
	{
		return FMoveAnyXCommandResult::OK(TEXT("walkik ground_offset 0.000 interp_speed 18.000 pelvis_z -10.000"));
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("walkik ground_offset %.3f interp_speed %.3f pelvis_z -10.000 left_offset %.3f %.3f %.3f right_offset %.3f %.3f %.3f"),
		IKState->WalkGroundOffset,
		IKState->WalkInterpSpeed,
		IKState->LeftWalkOffset.X,
		IKState->LeftWalkOffset.Y,
		IKState->LeftWalkOffset.Z,
		IKState->RightWalkOffset.X,
		IKState->RightWalkOffset.Y,
		IKState->RightWalkOffset.Z));
}

static FMoveAnyXCommandResult EgoStairIKSetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 5)
	{
		return FMoveAnyXCommandResult::Error(TEXT(
			"Usage: MoveAnyX.EgoStairIKSet <CharacterName> <GroundOffset> <InterpSpeed> <ContactOnHeight> <ContactOffHeight>"));
	}

	const FString CharName = Args[0];
	const float GroundOffset = FCString::Atof(*Args[1]);
	const float InterpSpeed = FMath::Max(0.0f, FCString::Atof(*Args[2]));
	const float ContactOnHeight = FMath::Max(0.0f, FCString::Atof(*Args[3]));
	const float ContactOffHeight = FMath::Max(ContactOnHeight + 0.01f, FCString::Atof(*Args[4]));

	FScopeLock Lock(&LocomotionIKStatesCS);
	FLocomotionIKState* IKState = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& State) {
		return State.CharacterName == *CharName;
	});
	if (IKState == nullptr)
	{
		IKState = &LocomotionIKStates.Add_GetRef(FLocomotionIKState());
		IKState->CharacterName = *CharName;
	}

	IKState->StairGroundOffset = GroundOffset;
	IKState->StairInterpSpeed = InterpSpeed;
	IKState->StairContactOnHeight = ContactOnHeight;
	IKState->StairContactOffHeight = ContactOffHeight;
	ResetStairFootState(*IKState);
	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("stairik ground_offset %.3f interp_speed %.3f contact_on %.3f contact_off %.3f"),
		IKState->StairGroundOffset,
		IKState->StairInterpSpeed,
		IKState->StairContactOnHeight,
		IKState->StairContactOffHeight));
}

static FMoveAnyXCommandResult EgoStairIKGetCmd(const TArray<FString>& Args, UWorld* World)
{
	if (Args.Num() < 1)
	{
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.EgoStairIKGet <CharacterName>"));
	}

	const FString CharName = Args[0];
	FScopeLock Lock(&LocomotionIKStatesCS);
	const FLocomotionIKState* IKState = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& State) {
		return State.CharacterName == *CharName;
	});
	if (IKState == nullptr)
	{
		return FMoveAnyXCommandResult::OK(TEXT(
			"stairik ground_offset 0.000 interp_speed 18.000 contact_on 10.000 contact_off 22.000 pelvis_z 0.000 planner inactive"));
	}

	return FMoveAnyXCommandResult::OK(FString::Printf(
		TEXT("stairik ground_offset %.3f interp_speed %.3f contact_on %.3f contact_off %.3f "
			"left_planted %d left_alpha %.3f left_offset %.3f %.3f %.3f "
			"right_planted %d right_alpha %.3f right_offset %.3f %.3f %.3f reference_ready %d %s"),
		IKState->StairGroundOffset,
		IKState->StairInterpSpeed,
		IKState->StairContactOnHeight,
		IKState->StairContactOffHeight,
		IKState->bLeftStairPlanted ? 1 : 0,
		IKState->LeftStairAlpha,
		IKState->LeftStairOffset.X,
		IKState->LeftStairOffset.Y,
		IKState->LeftStairOffset.Z,
		IKState->bRightStairPlanted ? 1 : 0,
		IKState->RightStairAlpha,
		IKState->RightStairOffset.X,
		IKState->RightStairOffset.Y,
		IKState->RightStairOffset.Z,
		IKState->bStairReferenceReady ? 1 : 0,
		*EgoStairs::Describe(IKState->CharacterName)));
}

// ── SimCapture control (console commands) ──────────────────
// Finds the first UCaptureManager on the named ego actor, creating one lazily
// via C++ NewObject + RegisterComponent (no blueprint wiring required).
static UCaptureManager* GetOrCreateCaptureManager(UWorld* World, const FString& ActorName)
{
	if (!World) return nullptr;
	for (TActorIterator<AActor> It(World); It; ++It)
	{
		if (It->GetName() != ActorName) continue;
		AActor* Actor = *It;
		UCaptureManager* Mgr = Actor->FindComponentByClass<UCaptureManager>();
		if (IsValid(Mgr))
		{
			return Mgr;
		}
		// Create lazily
		Mgr = NewObject<UCaptureManager>(Actor);
		Mgr->RegisterComponent();
		UE_LOG(LogTemp, Log, TEXT("[SimCapture] Created UCaptureManager on %s"), *ActorName);
		return Mgr;
	}
	return nullptr;
}

static FMoveAnyXCommandResult SimCaptureStartCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 2)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SimCaptureStart <ActorName> <OutputDir> [MaxFrames]"));

	FString ActorName = Args[0];
	FString OutputDir = Args[1];
	int32 MaxFrames = Args.Num() > 2 ? FCString::Atoi(*Args[2]) : 0;

	UCaptureManager* Mgr = GetOrCreateCaptureManager(World, ActorName);
	if (!IsValid(Mgr))
		return FMoveAnyXCommandResult::Error(FString::Printf(TEXT("No actor '%s'"), *ActorName));

	if (Mgr->StartCapture(OutputDir, MaxFrames))
		return FMoveAnyXCommandResult::OK(TEXT("capture_started"));
	return FMoveAnyXCommandResult::Error(TEXT("already_capturing"));
}

static FMoveAnyXCommandResult SimCaptureStopCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SimCaptureStop <ActorName>"));

	UWorld* W = World;
	FString ActorName = Args[0];
	for (TActorIterator<AActor> It(W); It; ++It)
	{
		if (It->GetName() != ActorName) continue;
		UCaptureManager* Mgr = It->FindComponentByClass<UCaptureManager>();
		if (IsValid(Mgr))
		{
			Mgr->StopCapture();
			return FMoveAnyXCommandResult::OK(TEXT("capture_stopped"));
		}
	}
	return FMoveAnyXCommandResult::Error(TEXT("No UCaptureManager on actor"));
}

static FMoveAnyXCommandResult SimCaptureStatusCmd(const TArray<FString>& Args, UWorld* World)
{
	if (!IsValid(World)) return FMoveAnyXCommandResult::Error(TEXT("No valid world"));
	if (Args.Num() < 1)
		return FMoveAnyXCommandResult::Error(TEXT("Usage: MoveAnyX.SimCaptureStatus <ActorName>"));

	FString ActorName = Args[0];
	for (TActorIterator<AActor> It(World); It; ++It)
	{
		if (It->GetName() != ActorName) continue;
		UCaptureManager* Mgr = It->FindComponentByClass<UCaptureManager>();
		if (IsValid(Mgr))
		{
			return FMoveAnyXCommandResult::OK(FString::Printf(TEXT("%d"), Mgr->GetCapturedFrameCount()));
		}
	}
	return FMoveAnyXCommandResult::Error(TEXT("No UCaptureManager on actor"));
}

// ── Module ─────────────────────────────────────────────────────
class FMoveAnyXModule : public FDefaultModuleImpl
{
	// Static engine delegates and console commands live for the process lifetime.
	virtual bool SupportsDynamicReloading() override { return false; }
	virtual void StartupModule() override
	{
		auto& Console = IConsoleManager::Get();

		Console.RegisterConsoleCommand(
			TEXT("WalkEgo"), TEXT("Apply persistent velocity to a Character."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(WalkEgo), ECVF_Default);

		Console.RegisterConsoleCommand(
			TEXT("SpawnEgoCameraScene"), TEXT("Spawn AEgoCameraActor (vrun-safe 2-arg)."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(SpawnEgoCameraScene), ECVF_Default);
		Console.RegisterConsoleCommand(
			TEXT("SpawnBoneCam"), TEXT("Spawn AEgoCameraActor attached to a bone (poses view camera)."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(SpawnBoneCam), ECVF_Default);
		Console.RegisterConsoleCommand(
			TEXT("SpawnEgoCamera"), TEXT("Spawn AEgoCameraActor."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(SpawnEgoCamera), ECVF_Default);
		Console.RegisterConsoleCommand(
			TEXT("EgoListCameras"), TEXT("List cameras."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(EgoListCameras), ECVF_Default);
		Console.RegisterConsoleCommand(
			TEXT("EgoDestroyCamera"), TEXT("Destroy camera by label."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(EgoDestroyCamera), ECVF_Default);
		Console.RegisterConsoleCommand(
			TEXT("EgoDestroyAllCameras"), TEXT("Destroy all cameras."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(EgoDestroyAllCameras), ECVF_Default);

		Console.RegisterConsoleCommand(
			TEXT("EgoTeleportHome"), TEXT("Teleport character to home position."),
			FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(EgoTeleportHome), ECVF_Default);

		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoWalk"), TEXT("Set persistent walk velocity for a Character."), EgoWalkCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoTurn"), TEXT("Rotate character's yaw continuously (deg/sec)."), EgoTurnCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoHeadSet"), TEXT("Set character head angles immediately. Args: <ActorName> <Pitch> <Yaw> <Roll>"), EgoHeadSetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoHeadGet"), TEXT("Get character head current/target angles."), EgoHeadGetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoMoveTo"), TEXT("Pathfind character to navmesh destination."), EgoMoveToCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoLocomotion"), TEXT("Set locomotion animation mode. Args: <ActorName> <0|1|2>"), EgoLocomotionCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoWalkIKSet"), TEXT("Configure Walk IK. Args: <ActorName> <GroundOffset> <InterpSpeed>"), EgoWalkIKSetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoWalkIKGet"), TEXT("Get Walk IK parameters and current offsets."), EgoWalkIKGetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoStairIKSet"), TEXT("Configure Stair IK. Args: <ActorName> <GroundOffset> <InterpSpeed> <ContactOnHeight> <ContactOffHeight>"), EgoStairIKSetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.EgoStairIKGet"), TEXT("Get Stair IK parameters, contact state, and current offsets."), EgoStairIKGetCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SimCaptureStart"), TEXT("Start SimCapture on actor. Args: <ActorName> <OutputDir> [MaxFrames]"), SimCaptureStartCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SimCaptureStop"), TEXT("Stop SimCapture on actor. Args: <ActorName>"), SimCaptureStopCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SimCaptureStatus"), TEXT("Get captured frame count for actor. Args: <ActorName>"), SimCaptureStatusCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SceneOpen"), TEXT("Open a level by name"), SceneOpenCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SceneLoadWithEgo"), TEXT("Open a level, then auto-spawn SMPLCharacter_C_1 with fp+tp cameras."), SceneLoadWithEgoCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SceneSpawnEgo"), TEXT("Spawn an ego actor. Args: <ClassNameOrPath> <ActorName> <X> <Y> <Z> <Yaw>"), SceneSpawnEgoCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SceneSpawnEgoAuto"), TEXT("Spawn ego at PlayerStart/NavMesh/ground and attach fp+tp cameras."), SceneSpawnEgoAutoCmd);
		RegisterMoveAnyXCommand(TEXT("MoveAnyX.SceneSetupEgo"), TEXT("Attach standard ego cameras. Args: <ActorName> <fp|tp|fp+tp>"), SceneSetupEgoCmd);

		FCoreUObjectDelegates::PostLoadMapWithWorld.AddStatic(OnScenePostLoadMapWithWorld);
		FWorldDelegates::OnWorldPostActorTick.AddStatic(OnWorldPostActorTick);
		FWorldDelegates::OnWorldCleanup.AddStatic(EgoStairs::OnWorldCleanup);
	}
};

IMPLEMENT_MODULE(FMoveAnyXModule, MoveAnyX);
