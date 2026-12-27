#include "AnimNode_EgoHandContact.h"
#include "HumanoidLocomotionLibrary.h"
#include "Animation/AnimInstance.h"
#include "Components/SkeletalMeshComponent.h"
#include "TwoBoneIK.h"

FAnimNode_EgoHandContact::FAnimNode_EgoHandContact()
{
    Left.Proximal.BoneName = TEXT("left_shoulder");
    Left.Bend.BoneName = TEXT("left_elbow");
    Left.Distal.BoneName = TEXT("left_wrist");
    Right.Proximal.BoneName = TEXT("right_shoulder");
    Right.Bend.BoneName = TEXT("right_elbow");
    Right.Distal.BoneName = TEXT("right_wrist");
}
void FAnimNode_EgoHandContact::PreUpdate(const UAnimInstance* Anim)
{
    Targets[0] = Targets[1] = FEgoHandIKTarget();
    LeanBone = NAME_None;
    const auto* Mesh = Anim ? Anim->GetSkelMeshComponent() : nullptr;
    if (!Mesh || !Mesh->GetOwner()) return;
    Component = Mesh->GetComponentTransform();
    if (const auto* Locomotion = Mesh->GetOwner()->FindComponentByClass<UHumanoidLocomotionComponent>())
    {
        for (int32 I = 0; I < 2; ++I) Targets[I] = Locomotion->HandContact(I);
        if (!Locomotion->GetVaultTorsoLean(LeanBone, WorldLean)) LeanBone = NAME_None;
    }
}
void FAnimNode_EgoHandContact::InitializeBoneReferences(const FBoneContainer& Bones)
{
    Left.Initialize(Bones);
    Right.Initialize(Bones);
}
bool FAnimNode_EgoHandContact::IsValidToEvaluate(const USkeleton*, const FBoneContainer& Bones)
{
    return Left.IsValid(Bones) && Right.IsValid(Bones);
}
void FAnimNode_EgoHandContact::EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output, TArray<FBoneTransform>& Out)
{
    const auto& Bones = Output.Pose.GetPose().GetBoneContainer();
    FVector Pivot = FVector::ZeroVector;
    FQuat Lean = FQuat::Identity;
    if (!LeanBone.IsNone())
    {
        FBoneReference Torso;
        Torso.BoneName = LeanBone;
        Torso.Initialize(Bones);
        if (Torso.IsValidToEvaluate(Bones))
        {
            const auto Index = Torso.GetCompactPoseIndex(Bones);
            FTransform Transform = Output.Pose.GetComponentSpaceTransform(Index);
            Pivot = Transform.GetLocation();
            Lean = Component.GetRotation().Inverse() * WorldLean * Component.GetRotation();
            Transform.SetRotation(Lean * Transform.GetRotation());
            Out.Emplace(Index, Transform);
        }
    }
    for (int32 I = 0; I < 2; ++I)
    {
        if (Targets[I].Weight <= 0.f) continue;
        const FEgoLimbBones& Arm = I == 0 ? Left : Right;
        const auto Shoulder = Arm.Proximal.GetCompactPoseIndex(Bones);
        const auto Elbow = Arm.Bend.GetCompactPoseIndex(Bones);
        const auto Wrist = Arm.Distal.GetCompactPoseIndex(Bones);
        FTransform A = Output.Pose.GetComponentSpaceTransform(Shoulder);
        FTransform B = Output.Pose.GetComponentSpaceTransform(Elbow);
        FTransform C = Output.Pose.GetComponentSpaceTransform(Wrist);
        if (!Lean.IsIdentity())
            for (FTransform* Transform : {&A, &B, &C})
            {
                Transform->SetLocation(Pivot + Lean.RotateVector(Transform->GetLocation() - Pivot));
                Transform->SetRotation(Lean * Transform->GetRotation());
            }
        const FTransform Desired = Targets[I].Wrist.GetRelativeTransform(Component);
        const FVector Goal = Component.InverseTransformPosition(Targets[I].ResolvePosition(Component.TransformPosition(C.GetLocation())));
        // Preserve the animated elbow bend plane; disallow limb stretching.
        const FVector Pole = B.GetLocation() + (B.GetLocation() - (A.GetLocation() + C.GetLocation()) * .5f).GetSafeNormal() * 30.f;
        const FQuat Rotation = FQuat::Slerp(C.GetRotation(), Desired.GetRotation(), Targets[I].Weight);
        AnimationCore::SolveTwoBoneIK(A, B, C, Pole, Goal, false, 1., 1.);
        C.SetRotation(Rotation);
        Out.Emplace(Shoulder, A); Out.Emplace(Elbow, B); Out.Emplace(Wrist, C);
    }
    Out.Sort(FCompareBoneTransformIndex());
}
