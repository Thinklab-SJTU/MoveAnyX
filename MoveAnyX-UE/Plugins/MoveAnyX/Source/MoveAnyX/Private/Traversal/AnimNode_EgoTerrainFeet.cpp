#include "AnimNode_EgoTerrainFeet.h"

#include "Components/SkeletalMeshComponent.h"
#include "Animation/AnimClassInterface.h"
#include "Animation/AnimInstanceProxy.h"
#include "Animation/AnimSequence.h"
#include "PoseSearch/AnimNode_MotionMatching.h"
#include "EgoLegIK.h"
#include "EgoTerrainAnimInstance.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "HumanoidLocomotionLibrary.h"
#include "TwoBoneIK.h"
#include "UObject/UnrealType.h"

namespace
{
TAutoConsoleVariable<int32> GroundClearanceEnabled(TEXT("ego.Locomotion.GroundClearance"), 1,
    TEXT("Keep the evaluated sole above the local walkable floor during ground gait and turns."));

const FAnimNode_EgoTerrainFeet* GroundClearanceNode(const UAnimInstance& Anim)
{
    const IAnimClassInterface* Graph = IAnimClassInterface::GetFromClass(Anim.GetClass());
    const FAnimNode_EgoTerrainFeet* Terrain = nullptr;
    if (Graph) for (const FStructProperty* Property : Graph->GetAnimNodeProperties())
    {
        if (!Property || Property->Struct != FAnimNode_EgoTerrainFeet::StaticStruct()) continue;
        const auto* Node = Property->ContainerPtrToValuePtr<FAnimNode_EgoTerrainFeet>(&Anim);
        if (Node->bGroundClearanceOnly) return Node;
        if (!Terrain) Terrain = Node;
    }
    return Terrain;
}
}

void FEgoLimbBones::Initialize(const FBoneContainer& Bones)
{
    Proximal.Initialize(Bones);
    Bend.Initialize(Bones);
    Distal.Initialize(Bones);
}

bool FEgoLimbBones::IsValid(const FBoneContainer& Bones) const
{
    return Proximal.IsValidToEvaluate(Bones) && Bend.IsValidToEvaluate(Bones)
        && Distal.IsValidToEvaluate(Bones);
}

void FAnimNode_EgoTerrainFeet::QueueTurn(FAnimNode_MotionMatching* Matching, UAnimSequence* Sequence,
    float BlendSeconds, float ClipYawDegrees)
{
    PendingTurnPlayer = Matching;
    PendingTurnSequence = Sequence;
    PendingTurnBlend = BlendSeconds;
    if (Sequence)
    {
        TurnBlendStack = Matching;
        if (FMath::IsNearlyZero(ClipYawDegrees))
            TurnClipBasis.Remove(Sequence);
        else
            TurnClipBasis.Add(Sequence, FRotator(0.f, ClipYawDegrees, 0.f).Quaternion());
    }
}

void FAnimNode_EgoTerrainFeet::UpdateComponentPose_AnyThread(const FAnimationUpdateContext& Context)
{
    if (PendingTurnPlayer && PendingTurnSequence && Context.AnimInstanceProxy->GetSkeleton())
    {
        PendingTurnPlayer->SetDatabasesToSearch({}, EPoseSearchInterruptMode::ForceInterruptAndInvalidateContinuingPose);
        PendingTurnPlayer->BlendTo(Context, PendingTurnSequence, 0.f, false, false, nullptr,
            PendingTurnBlend, nullptr, EAlphaBlendOption::Cubic);
        QueueTurn(nullptr, nullptr, 0.f);
    }
    FAnimNode_SkeletalControlBase::UpdateComponentPose_AnyThread(Context);
}

void FAnimNode_EgoTerrainFeet::EvaluateComponentPose_AnyThread(FComponentSpacePoseContext& Output)
{
    FAnimNode_SkeletalControlBase::EvaluateComponentPose_AnyThread(Output);
    if (!TurnBlendStack || TurnClipBasis.IsEmpty() || Output.Pose.GetPose().GetNumBones() == 0) return;

    // Each profile clip has its own fixed root basis. Carry it through the
    // engine's incoming and outgoing player weights until the clip has faded.
    // The authored gait, hip twist and shoulder twist remain in the local pose.
    FQuat Basis = FQuat::Identity;
    const auto& Players = TurnBlendStack->AnimPlayers;
    for (int32 I = Players.Num() - 1; I >= 0; --I)
    {
        const auto& Player = Players[I];
        const FQuat* ClipBasis = TurnClipBasis.Find(Player.GetAnimationAsset());
        const FQuat Target = ClipBasis ? *ClipBasis : FQuat::Identity;
        Basis = I == Players.Num() - 1 ? Target :
            FQuat::FastLerp(Basis, Target, Player.GetBlendInWeight()).GetNormalized();
    }
    if (Basis.IsIdentity()) return;
    const FCompactPoseBoneIndex RootIndex(0);
    FTransform Root = Output.Pose.GetComponentSpaceTransform(RootIndex);
    Root.SetRotation(Basis * Root.GetRotation());
    Root.SetTranslation(Basis.RotateVector(Root.GetTranslation()));
    const FBoneTransform Changed(RootIndex, Root);
    Output.Pose.SafeSetCSBoneTransforms(MakeArrayView(&Changed, 1));
}

void FAnimNode_EgoTerrainFeet::PreUpdate(const UAnimInstance* Anim)
{
    const auto* State = Cast<UEgoTerrainAnimInstance>(Anim);
    const USkeletalMeshComponent* Mesh = Anim ? Anim->GetSkelMeshComponent() : nullptr;
    const AActor* Owner = Mesh ? Mesh->GetOwner() : nullptr;
    bEnable = Owner != nullptr;
    if (!bEnable) return;

    Component = Mesh->GetComponentTransform();
    const auto* Locomotion = Owner->FindComponentByClass<UHumanoidLocomotionComponent>();
    BodyRight = Component.InverseTransformVectorNoScale(Owner->GetActorRightVector());
    if (GroundGraphClass.Get() != Anim->GetClass())
    {
        GroundGraphClass = Anim->GetClass();
        bOwnsGroundClearance = GroundClearanceNode(*Anim) == this;
        if (bOwnsGroundClearance)
            UE_LOG(LogTemp, Display, TEXT("Ground sole solver: %s, %s"),
                *GetPathNameSafe(Anim->GetClass()), bGroundClearanceOnly ? TEXT("terminal node") : TEXT("after terrain leg IK"));
    }
    const auto* Character = Cast<ACharacter>(Owner);
    const auto* Move = Character ? Character->GetCharacterMovement() : nullptr;
    bApplyGroundClearance = bOwnsGroundClearance && GroundClearanceEnabled.GetValueOnGameThread() != 0 &&
        Locomotion && Move && Locomotion->UsesGroundSoleClearance(Mesh->GetAnimInstance()) &&
        Move->IsMovingOnGround() && Move->CurrentFloor.IsWalkableFloor();
    if (bApplyGroundClearance)
    {
        EgoLocomotion::ReadGroundContactWeights(*Character, GroundContactWeights);
        if (USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset(); SoleMesh.Get() != Asset)
        {
            SoleMesh = Asset;
            Soles[0] = Asset ? NavigationFootLock::BuildSoleSamples(*Asset, Left.Distal.BoneName) : TArray<NavigationFootLock::FSoleSample>();
            Soles[1] = Asset ? NavigationFootLock::BuildSoleSamples(*Asset, Right.Distal.BoneName) : TArray<NavigationFootLock::FSoleSample>();
        }
        FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoGroundSole), true, Owner);
        const auto& BaseHit = Move->CurrentFloor.HitResult;
        const FPlane BasePlane(BaseHit.ImpactPoint, BaseHit.ImpactNormal);
        for (int32 Side = 0; Side < 2; ++Side)
        {
            FloorPlanes[Side].Reset();
            if (Soles[Side].IsEmpty()) continue;
            const FVector Point = Mesh->GetSocketLocation((Side == 0 ? Left : Right).Distal.BoneName);
            FHitResult Hit;
            if (Owner->GetWorld()->LineTraceSingleByChannel(Hit, Point + FVector(0,0,55),
                Point - FVector(0,0,180), ECC_Visibility, Params) &&
                Hit.ImpactNormal.Z >= Move->GetWalkableFloorZ() &&
                FMath::Abs(BasePlane.PlaneDot(Hit.ImpactPoint)) <= Move->MaxStepHeight)
            {
                FloorPlanes[Side] = FPlane(Hit.ImpactPoint, Hit.ImpactNormal);
            }
            else
            {
                // On an exposed platform edge the ankle probe can hit a
                // different floor while the heel is still over this landing.
                // Retain the current walking floor as a lower bound, but do
                // not pull the foot down to a surface the ankle did not see.
                FloorPlanes[Side] = BasePlane;
                GroundContactWeights[Side] = 0.f;
            }
        }
    }
    if (bGroundClearanceOnly)
    {
        bEnable = bApplyGroundClearance;
        return;
    }
    bEnable = State != nullptr;
    if (!bEnable) return;
    bVault = Locomotion && Locomotion->GetVaultFootTargets(VaultFeet);
    if (bVault) return;
    const bool bTerrainGoals = State->EnableFootIK && State->FootIKAlpha > KINDA_SMALL_NUMBER;
    PelvisOffset = bTerrainGoals ? State->PelvisIKOffset * State->FootIKAlpha : FVector::ZeroVector;
    FootTargets[0] = State->LeftAnkleIKOffset;
    FootTargets[1] = State->RightAnkleIKOffset;
    FootWeights[0] = bTerrainGoals ? State->LeftFootIKAlpha : 0.0f;
    FootWeights[1] = bTerrainGoals ? State->RightFootIKAlpha : 0.0f;
    bAbsolute = State->bWorldFootTargets;
}

void FAnimNode_EgoTerrainFeet::InitializeBoneReferences(const FBoneContainer& Bones)
{
    Pelvis.Initialize(Bones);
    Left.Initialize(Bones);
    Right.Initialize(Bones);
}

bool FAnimNode_EgoTerrainFeet::IsValidToEvaluate(const USkeleton*, const FBoneContainer& Bones)
{
    return Pelvis.IsValidToEvaluate(Bones) && Left.IsValid(Bones) && Right.IsValid(Bones);
}

void FAnimNode_EgoTerrainFeet::ApplyGroundClearance(FComponentSpacePoseContext& Output,
    TArray<FBoneTransform>& Out)
{
    const FBoneContainer& Bones = Output.Pose.GetPose().GetBoneContainer();
    for (int32 Side = 0; Side < 2; ++Side)
    {
        if (!FloorPlanes[Side]) continue;
        const FPlane& Floor = FloorPlanes[Side].GetValue();
        const auto& Limb = Side == 0 ? Left : Right;
        const FCompactPoseBoneIndex Indices[] = {Limb.Proximal.GetCompactPoseIndex(Bones),
            Limb.Bend.GetCompactPoseIndex(Bones), Limb.Distal.GetCompactPoseIndex(Bones)};
        const FTransform Original[] = {Output.Pose.GetComponentSpaceTransform(Indices[0]),
            Output.Pose.GetComponentSpaceTransform(Indices[1]), Output.Pose.GetComponentSpaceTransform(Indices[2])};
        FTransform Solved[] = {Original[0], Original[1], Original[2]};
        auto LowestGap = [&]()
        {
            double Gap = TNumericLimits<double>::Max();
            for (const auto& Sample : Soles[Side])
            {
                FVector Point = FVector::ZeroVector;
                float Weight = 0.f;
                for (const auto& Influence : Sample.Weights)
                {
                    FBoneReference Bone(Influence.Bone);
                    Bone.Initialize(Bones);
                    const auto Index = Bone.GetCompactPoseIndex(Bones);
                    if (Index == INDEX_NONE) continue;
                    FTransform Pose = Output.Pose.GetComponentSpaceTransform(Index);
                    for (auto Parent = Index; Parent != INDEX_NONE; Parent = Bones.GetParentBoneIndex(Parent))
                    {
                        const int32 Chain = Parent == Indices[2] ? 2 : Parent == Indices[1] ? 1 : Parent == Indices[0] ? 0 : INDEX_NONE;
                        if (Chain == INDEX_NONE) continue;
                        Pose = Pose.GetRelativeTransform(Original[Chain]) * Solved[Chain];
                        break;
                    }
                    Point += Pose.TransformPosition(Influence.Local) * Influence.Weight;
                    Weight += Influence.Weight;
                }
                if (Weight > .999f) Gap = FMath::Min(Gap, Floor.PlaneDot(Component.TransformPosition(Point / Weight)));
            }
            return Gap;
        };
        const FVector Hip = Original[0].GetLocation(), Knee = Original[1].GetLocation(), Ankle = Original[2].GetLocation();
        const double Thigh = FVector::Distance(Hip, Knee), Shin = FVector::Distance(Knee, Ankle);
        const double LegLength = Thigh + Shin;
        const double InitialGap = LowestGap();
        constexpr double ContactGap = .1;
        if (InitialGap == TNumericLimits<double>::Max()) continue;
        if (InitialGap >= -.03 && (GroundContactWeights[Side] <= UE_SMALL_NUMBER || InitialGap <= ContactGap)) continue;
        // A locked foot should touch the floor. Ease out downward correction
        // as the same support releases; an unlocked swing only gets a floor.
        const double DesiredGap = InitialGap < 0. ? ContactGap
            : FMath::Lerp(InitialGap, ContactGap, double(GroundContactWeights[Side]));
        const FVector PerCm = Component.InverseTransformVector(FVector::UpVector);
        const FVector Up = PerCm.GetSafeNormal();
        if (Up.IsNearlyZero()) continue;
        const FVector Leg = Ankle - Hip;
        const double Height = FVector::DotProduct(Leg, Up);
        const double MaxHeight = FMath::Sqrt(FMath::Max(0., FMath::Square(LegLength) -
            (Leg - Up * Height).SizeSquared()));
        double Correction = 0.;
        // The knee-side weights on some sole vertices move when the leg bends.
        // Recheck the skinned points after solving, without moving the pelvis.
        for (int32 Pass = 0; Pass < 2; ++Pass)
        {
            const double Gap = Pass == 0 ? InitialGap : LowestGap();
            if (FMath::Abs(DesiredGap - Gap) <= .03) break;
            Correction += (DesiredGap - Gap) / Floor.Z;
            const double ReachableHeight = FMath::Clamp(Height + Correction * PerCm.Size(), -MaxHeight, MaxHeight);
            const FVector Goal = Ankle + Up * (ReachableHeight - Height);
            const FVector Aim = (Goal - Hip).GetSafeNormal();
            if (Aim.IsNearlyZero()) break;
            const FVector Bend = EgoLegIK::BendDirection(Hip, Knee, Ankle, Aim, BodyRight, LegLength);
            if (Bend.IsNearlyZero()) break;
            const double Reach = FMath::Max(FVector::Distance(Goal, Hip), EgoLegIK::MinReach(Thigh, Shin));
            for (int32 J = 0; J < 3; ++J) Solved[J] = Original[J];
            AnimationCore::SolveTwoBoneIK(Solved[0], Solved[1], Solved[2], Hip + Bend * LegLength,
                Hip + Aim * Reach, false, 1.f, 1.f);
            Solved[2].SetRotation(Original[2].GetRotation());
        }
        if (!FMath::IsNearlyZero(Correction))
        {
            for (int32 J = 0; J < 3; ++J)
            {
                auto* Existing = Out.FindByPredicate([&](const FBoneTransform& Transform) {
                    return Transform.BoneIndex == Indices[J];
                });
                if (Existing) Existing->Transform = Solved[J];
                else Out.Emplace(Indices[J], Solved[J]);
            }
        }
    }
    Out.Sort(FCompareBoneTransformIndex());
}

void FAnimNode_EgoTerrainFeet::EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output,
    TArray<FBoneTransform>& Out)
{
    if (!bEnable) return;
    if (bGroundClearanceOnly)
    {
        ApplyGroundClearance(Output, Out);
        return;
    }
    const FBoneContainer& Bones = Output.Pose.GetPose().GetBoneContainer();
    const FCompactPoseBoneIndex Body = Pelvis.GetCompactPoseIndex(Bones);
    if (!bVault && !PelvisOffset.IsNearlyZero())
    {
        FTransform BodyTransform = Output.Pose.GetComponentSpaceTransform(Body);
        BodyTransform.AddToTranslation(PelvisOffset);
        Out.Emplace(Body, BodyTransform);
    }

    for (int32 Side = 0; Side < 2; ++Side)
    {
        const float Weight = FMath::Clamp(FootWeights[Side], 0.0f, 1.0f);
        const FEgoLimbBones& Limb = Side == 0 ? Left : Right;
        const auto Hip = Limb.Proximal.GetCompactPoseIndex(Bones);
        const auto Knee = Limb.Bend.GetCompactPoseIndex(Bones);
        const auto Ankle = Limb.Distal.GetCompactPoseIndex(Bones);
        FTransform Upper = Output.Pose.GetComponentSpaceTransform(Hip);
        FTransform Lower = Output.Pose.GetComponentSpaceTransform(Knee);
        FTransform Foot = Output.Pose.GetComponentSpaceTransform(Ankle);
        if (bVault)
        {
            if (!VaultFeet[Side].bActive) continue;
            const FQuat Rotation = Foot.GetRotation();
            AnimationCore::SolveTwoBoneIK(Upper, Lower, Foot,
                Component.InverseTransformPosition(VaultFeet[Side].Knee),
                Component.InverseTransformPosition(VaultFeet[Side].Ankle), false, 1., 1.);
            Foot.SetRotation(Rotation);
            Out.Emplace(Hip, Upper);
            Out.Emplace(Knee, Lower);
            Out.Emplace(Ankle, Foot);
            continue;
        }
        const FVector AuthoredFoot = Foot.GetLocation();
        Upper.AddToTranslation(PelvisOffset);
        Lower.AddToTranslation(PelvisOffset);
        Foot.AddToTranslation(PelvisOffset);

        const FVector Goal = bAbsolute ? Component.InverseTransformPosition(FootTargets[Side])
            : AuthoredFoot + FootTargets[Side];
        const FVector HipPos = Upper.GetLocation();
        const FVector KneePos = Lower.GetLocation();
        const FVector AnklePos = Foot.GetLocation();
        const FVector AuthoredLeg = AnklePos - HipPos;
        const FVector AuthoredAxis = AuthoredLeg.GetSafeNormal();
        const double Thigh = FVector::Distance(HipPos, KneePos);
        const double Shin = FVector::Distance(KneePos, AnklePos);
        // Leave room before the folded singularity, using the actual lengths.
        const double MinReach = EgoLegIK::MinReach(Thigh, Shin);
        // The actor's lateral axis defines the sagittal bend sign for any rig.
        // Correct an inverted or overfolded pose even without terrain goals.
        const bool bReversed = FVector::DotProduct(KneePos - HipPos, AuthoredAxis ^ BodyRight) < -KINDA_SMALL_NUMBER;
        if (Weight <= KINDA_SMALL_NUMBER && !bReversed && AuthoredLeg.SizeSquared() >= FMath::Square(MinReach)) continue;

        const FVector Effector = FMath::Lerp(AnklePos, Goal, Weight);
        const FVector TargetLeg = Effector - HipPos;
        const double TargetReach = TargetLeg.Size();
        const FVector Aim = TargetReach > KINDA_SMALL_NUMBER ? TargetLeg / TargetReach : AuthoredAxis;
        if (Aim.IsNearlyZero() || AuthoredAxis.IsNearlyZero()) continue;
        const double LegLength = Thigh + Shin;
        const FVector Bend = EgoLegIK::BendDirection(HipPos, KneePos, AnklePos, Aim, BodyRight, LegLength);
        if (Bend.IsNearlyZero()) continue;
        const FQuat AnkleRotation = Foot.GetRotation();
        const FVector ReachableEffector = HipPos + Aim * FMath::Max(TargetReach, MinReach);
        AnimationCore::SolveTwoBoneIK(Upper, Lower, Foot, HipPos + Bend * LegLength,
            ReachableEffector, false, 1.0f, 1.0f);
        Foot.SetRotation(AnkleRotation);
        Out.Emplace(Hip, Upper);
        Out.Emplace(Knee, Lower);
        Out.Emplace(Ankle, Foot);
    }
    Out.Sort(FCompareBoneTransformIndex());
    if (bApplyGroundClearance)
    {
        // Graphs with no separate terminal clearance node end their leg
        // controls here. Measure the pose after pelvis and leg IK, then emit
        // their combined transforms for the engine's usual alpha blending.
        if (Out.IsEmpty())
        {
            ApplyGroundClearance(Output, Out);
        }
        else
        {
            FComponentSpacePoseContext AfterTerrain(Output);
            AfterTerrain.Pose.CopyPose(Output.Pose);
            AfterTerrain.Pose.SafeSetCSBoneTransforms(Out);
            ApplyGroundClearance(AfterTerrain, Out);
        }
    }
}
