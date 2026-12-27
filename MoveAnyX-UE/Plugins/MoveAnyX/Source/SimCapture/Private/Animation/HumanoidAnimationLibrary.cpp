// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "HumanoidAnimationLibrary.h"
#include "HumanoidInteractionAnimInstance.h"
#include "Components/SkeletalMeshComponent.h"

UAnimActionComponent* UHumanoidAnimationLibrary::GetOrCreate(AActor* Humanoid)
{
	if (!IsValid(Humanoid)) return nullptr;

	if (UAnimActionComponent* Existing = Humanoid->FindComponentByClass<UAnimActionComponent>())
	{
		return Existing;
	}

	UAnimActionComponent* Component = NewObject<UAnimActionComponent>(Humanoid);
	if (!IsValid(Component)) return nullptr;
	Humanoid->AddInstanceComponent(Component);
	Component->RegisterComponent();
	return Component;
}

FAnimActionStatus UHumanoidAnimationLibrary::ConfigureAnimationAssets(
	AActor* Humanoid, const TMap<FString, FString>& AnimationAssets)
{
	UAnimActionComponent* Component = GetOrCreate(Humanoid);
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->ConfigureAnimationAssets(AnimationAssets);
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::ConfigureAnimationTransition(
	AActor* Humanoid, const float TransitionSeconds)
{
	UAnimActionComponent* Component = GetOrCreate(Humanoid);
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->SetTransitionDuration(TransitionSeconds);
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::ConfigureGroundedFootLock(
	AActor* Humanoid, const bool bEnable, const FVector LeftAnchorWorld,
	const FVector RightAnchorWorld, const FVector PelvisTargetWorld,
	const float PelvisTargetAlpha, const bool bMatchPelvisHeight)
{
	UAnimActionComponent* Component = GetOrCreate(Humanoid);
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	USkeletalMeshComponent* Mesh = Humanoid
		? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
	UHumanoidInteractionAnimInstance* Instance = Mesh
		? Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(Instance))
	{
		FAnimActionStatus Result = Component->GetStatus();
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("The current animation owner does not support grounded foot locking");
		return Result;
	}
	Instance->SetGroundedFootLock(
		bEnable, LeftAnchorWorld, RightAnchorWorld, PelvisTargetWorld,
		PelvisTargetAlpha, bMatchPelvisHeight);
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::PlayAnimation(AActor* Humanoid, const FString& ActionName, bool bLoop)
{
	UAnimActionComponent* Component = GetOrCreate(Humanoid);
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Action = ActionName;
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PlayAction(ActionName, bLoop ? -1 : 1);
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::ScheduleAnimations(AActor* Humanoid, const TArray<FAnimActionSpec>& Actions)
{
	UAnimActionComponent* Component = GetOrCreate(Humanoid);
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("Humanoid must be a valid actor with a skeletal mesh");
		return Result;
	}
	Component->PlayActions(Actions);
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::StopAnimation(AActor* Humanoid)
{
	UAnimActionComponent* Component = IsValid(Humanoid)
		? Humanoid->FindComponentByClass<UAnimActionComponent>() : nullptr;
	if (!IsValid(Component))
	{
		FAnimActionStatus Result;
		Result.State = EAnimActionState::Failed;
		Result.Error = TEXT("Humanoid has no animation component");
		return Result;
	}
	Component->StopAll();
	return Component->GetStatus();
}

FAnimActionStatus UHumanoidAnimationLibrary::GetAnimationStatus(AActor* Humanoid)
{
	const UAnimActionComponent* Component = IsValid(Humanoid)
		? Humanoid->FindComponentByClass<UAnimActionComponent>() : nullptr;
	if (!IsValid(Component)) return FAnimActionStatus();
	return Component->GetStatus();
}
