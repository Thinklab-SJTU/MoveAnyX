#include "ReplayRobotPlantLock.h"
#include "Dom/JsonObject.h"

namespace
{
double G1PlantSmoothUnit(double Value)
{
    const double T = FMath::Clamp(Value, 0., 1.);
    return T*T*T*(T*(T*6.-15.)+10.);
}
double G1PlantAngleDegrees(const FQuat& A, const FQuat& B)
{
    return FMath::RadiansToDegrees(A.GetNormalized().AngularDistance(B.GetNormalized()));
}
void G1PlantAddVector(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FVector& Value)
{
    TArray<TSharedPtr<FJsonValue>> A;
    A.Add(MakeShared<FJsonValueNumber>(Value.X));
    A.Add(MakeShared<FJsonValueNumber>(Value.Y));
    A.Add(MakeShared<FJsonValueNumber>(Value.Z));
    Json->SetArrayField(Key, A);
}
void G1PlantAddRotation(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FQuat& Value)
{
    const FQuat Q = Value.GetNormalized();
    TArray<TSharedPtr<FJsonValue>> A;
    A.Add(MakeShared<FJsonValueNumber>(Q.X));
    A.Add(MakeShared<FJsonValueNumber>(Q.Y));
    A.Add(MakeShared<FJsonValueNumber>(Q.Z));
    A.Add(MakeShared<FJsonValueNumber>(Q.W));
    Json->SetArrayField(Key, A);
}
}

void FReplayRobotPlantLock::Reset() { *this = FReplayRobotPlantLock(); }

void FReplayRobotPlantLock::ReleaseUnsettledContact(const FTransform& LastContactPose, const FTransform& CurrentGroundedPose)
{
    TargetWorld = LastContactPose;
    // Recover from the last displayed contact toward the live swing, retaining
    // its actual mismatch rather than restarting from a zero release offset.
    BeginRelease(CurrentGroundedPose, TEXT("landing_cancelled"));
    bPlannedHandoff = true;
}

void FReplayRobotPlantLock::BeginRelease(const FTransform& CurrentPose, const TCHAR* Why)
{
    bLocked = false;
    bReleasing = true;
    ReleaseFromWorld = TargetWorld;
    ReleaseSeconds = 0.;
    ReleaseOffset = ReleaseFromWorld.GetLocation()-CurrentPose.GetLocation();
    ReleaseVelocityOffset = -GroundedVelocity;
    ReleaseRotationOffset = (ReleaseFromWorld.GetRotation()*CurrentPose.GetRotation().Inverse()).GetNormalized();
    // A larger accumulated placement difference gets more swing time. This
    // interpolates from the last stationary pose, so the first unlocked frame
    // does not immediately inherit the moving animation's foot velocity.
    const double Distance = FVector::Distance(ReleaseFromWorld.GetLocation(), CurrentPose.GetLocation());
    const double Angle = G1PlantAngleDegrees(ReleaseFromWorld.GetRotation(), CurrentPose.GetRotation());
    ReleaseDurationSeconds = FMath::Clamp(.18 + FMath::Max(Distance/300., Angle/900.), .18, .32);
    ReleaseWeight = 1.;
    ContactCandidateSeconds = 0.;
    Reason = Why;
}

FTransform FReplayRobotPlantLock::UpdatePose(const FTransform& GroundedAnkleWorld,
    float RawGap, float OtherGap, float DeltaSeconds, bool bOtherSupporting,
    const FVector* RawAnkleInActor, float RawAnkleSoleHeight, float RawToeDownDegrees,
    bool bReadyForFullPlant, bool bAllowNewContact, double PlantHeightCorrectionCm,
    int32 SupportOverride)
{
    bCapturedThisUpdate = false;
    bNewContactAllowed = bAllowNewContact;
    bSolveReported = false;
    bLockSatisfied = false;
    if (GroundedAnkleWorld.ContainsNaN() || !FMath::IsFinite(RawGap)
        || !FMath::IsFinite(OtherGap) || !FMath::IsFinite(DeltaSeconds))
    {
        Reset();
        Reason = TEXT("invalid_contact_input");
        return GroundedAnkleWorld;
    }

    const double Dt = FMath::Clamp(double(DeltaSeconds), 0., .1);
    if (Dt <= 1.e-6) return IsActive() ? TargetWorld : GroundedAnkleWorld;
    GroundedVelocity = bHasGroundedHistory ? (GroundedAnkleWorld.GetLocation()-PreviousGrounded.GetLocation())/Dt : FVector::ZeroVector;
    PreviousGrounded = GroundedAnkleWorld; bHasGroundedHistory = true;
    GapVelocity = bHasPreviousGap ? (double(RawGap)-PreviousGap)/Dt : 0.;
    PreviousGap = RawGap;
    bHasPreviousGap = true;
    if (RawAnkleInActor && !RawAnkleInActor->ContainsNaN())
    {
        RawLocalVelocity = bHasPreviousLocal ? (*RawAnkleInActor-PreviousLocal)/Dt : FVector::ZeroVector;
        PreviousLocal = *RawAnkleInActor;
        bHasPreviousLocal = true;
    }
    else { bHasPreviousLocal = false; RawLocalVelocity = FVector::ZeroVector; }

    // A toe may remain the minimum vertex while the heel starts lifting. Use
    // two independent authored-pose signals, expressed relative to this support
    // interval, instead of waiting for that last toe to clear the floor. The
    // absolute ankle/toe angles differ substantially between G1 and SMPL-X.
    bHeelSignalValid = FMath::IsFinite(RawAnkleSoleHeight)
        && FMath::IsFinite(RawToeDownDegrees) && RawAnkleSoleHeight > .1f;
    bHeelLiftSignal = false;
    if (bHeelSignalValid)
    {
        AnkleSoleHeight = RawAnkleSoleHeight;
        ToeDownDegrees = RawToeDownDegrees;
        ToeDownVelocity = bHasPreviousFootMetrics ?
            FMath::FindDeltaAngleDegrees(PreviousToeDownDegrees, ToeDownDegrees)/Dt : 0.;
        PreviousToeDownDegrees = ToeDownDegrees;
        bHasPreviousFootMetrics = true;
        if (!bHasSupportFootMetrics)
        {
            SupportMinAnkleSoleHeight = AnkleSoleHeight;
            SupportMinToeDownDegrees = ToeDownDegrees;
            bHasSupportFootMetrics = true;
        }
        // Keep the support reference during recovery, so a low toe rolling
        // farther downward cannot immediately be recaptured as a flat plant.
        if (!bReleasing)
        {
            SupportMinAnkleSoleHeight = FMath::Min(SupportMinAnkleSoleHeight, AnkleSoleHeight);
            SupportMinToeDownDegrees = FMath::Min(SupportMinToeDownDegrees, ToeDownDegrees);
        }
        HeelHeightRise = AnkleSoleHeight-SupportMinAnkleSoleHeight;
        HeelAngleRise = ToeDownDegrees-SupportMinToeDownDegrees;
        bHeelLiftSignal = HeelHeightRise > .45 && HeelAngleRise > 3. && ToeDownVelocity > 18.;
    }
    else
    {
        bHasPreviousFootMetrics = false;
        bHasSupportFootMetrics = false;
        ToeDownVelocity = HeelHeightRise = HeelAngleRise = 0.;
    }
    HeelLiftCandidateSeconds = bLocked && bHeelLiftSignal ? HeelLiftCandidateSeconds+Dt : 0.;
    HeelLiftCandidateFrames = bLocked && bHeelLiftSignal ? HeelLiftCandidateFrames+1 : 0;

    bool bJustReleased = false;
    const bool bPlannedSupport = SupportOverride == 1;
    const bool bPlannedSwing = SupportOverride == 0;
    if (bLocked)
    {
        SupportSeconds += Dt;
        SupportMinGap = FMath::Min(SupportMinGap, double(RawGap));
        const double Rise = double(RawGap)-SupportMinGap;
        // Relative rise is essential: fitted human soles can have a negative
        // raw gap. The other foot's support only permits the earlier threshold;
        // a clear lift also releases without it (running / genuine flight).
        const bool bHandoffLift = bOtherSupporting && Rise > 1.2 && GapVelocity > 8.;
        const bool bClearLift = Rise > 1.8 && GapVelocity > 4.;
        const bool bAlreadyAirborne = Rise > 3. && RawGap > OtherGap+1.2f;
        const bool bHeelLift = HeelLiftCandidateFrames >= 2 && HeelLiftCandidateSeconds >= .04;
        if (bPlannedSwing || (!bPlannedSupport && (bHeelLift || bHandoffLift || bClearLift || bAlreadyAirborne)))
        {
            BeginRelease(GroundedAnkleWorld, bPlannedSwing ? TEXT("ground_support_handoff") :
                bHeelLift ? TEXT("animation_heel_lift") :
                (bHandoffLift ? TEXT("animation_lift_handoff") : TEXT("animation_lift")));
            bPlannedHandoff = bPlannedSwing;
            bJustReleased = true;
        }
    }

    if (bPlannedSupport && bReleasing)
        bReleasing = false;
    if (!bLocked && !bReleasing)
    {
        // Require a brief low, non-rising interval. A low foot already swinging
        // upward is not support. Do not infer support from the corrected foot,
        // nor release because the route/solver has accumulated a large error.
        const bool bContactCandidate = bPlannedSupport ||
            (!bPlannedSwing && bAllowNewContact && RawGap <= 3.f && RawGap <= OtherGap+.65f
                && GapVelocity <= 8. && !bHeelLiftSignal);
        ContactCandidateSeconds = bContactCandidate ? ContactCandidateSeconds+Dt : 0.;
        if (bPlannedSupport || (ContactCandidateSeconds >= .04 && bReadyForFullPlant))
        {
            bLocked = true;
            AnchorWorld = GroundedAnkleWorld;
            AnchorWorld.AddToTranslation(FVector(0., 0., PlantHeightCorrectionCm));
            AnchorWorld.NormalizeRotation();
            TargetWorld = AnchorWorld;
            CapturedGap = SupportMinGap = RawGap;
            if (bHeelSignalValid)
            {
                SupportMinAnkleSoleHeight = AnkleSoleHeight;
                SupportMinToeDownDegrees = ToeDownDegrees;
                bHasSupportFootMetrics = true;
            }
            HeelHeightRise = HeelAngleRise = HeelLiftCandidateSeconds = 0.;
            HeelLiftCandidateFrames = 0;
            SupportSeconds = 0.;
            ReleaseWeight = 1.;
            ContactCandidateSeconds = 0.;
            bCapturedThisUpdate = true;
            Reason = TEXT("support_pose_captured");
        }
        else
        {
            TargetWorld = GroundedAnkleWorld;
            ReleaseWeight = 0.;
            Reason = bContactCandidate ? (bReadyForFullPlant ? TEXT("confirming_contact") : TEXT("settling_contact")) : TEXT("swing_or_no_contact");
        }
    }

    if (bLocked)
    {
        // This is the contract: all three position axes AND world rotation are
        // immutable for the whole support interval. Solver failure is reported,
        // never repaired here by moving/replacing/scaling the anchor.
        TargetWorld = AnchorWorld;
    }
    else if (bReleasing)
    {
        if (!bJustReleased) ReleaseSeconds += Dt;
        const double Blend = G1PlantSmoothUnit(ReleaseSeconds/ReleaseDurationSeconds);
        TargetWorld = GroundedAnkleWorld;
        TargetWorld.SetLocation(FMath::Lerp(ReleaseFromWorld.GetLocation(), GroundedAnkleWorld.GetLocation(), Blend));
        TargetWorld.SetRotation(FQuat::Slerp(ReleaseFromWorld.GetRotation(), GroundedAnkleWorld.GetRotation(), Blend).GetNormalized());
        if (bPlannedHandoff)
        {
            // Inertialize only the initial mismatch. The moving authored swing
            // stays live, instead of repeatedly blending it from a stale anchor.
            const double U=FMath::Clamp(ReleaseSeconds/ReleaseDurationSeconds,0.,1.);
            const double VelocityBasis=U-6.*U*U*U+8.*U*U*U*U-3.*U*U*U*U*U;
            TargetWorld.SetLocation(GroundedAnkleWorld.GetLocation()+ReleaseOffset*(1.-Blend)+ReleaseVelocityOffset*(ReleaseDurationSeconds*VelocityBasis));
            TargetWorld.SetRotation((FQuat::Slerp(ReleaseRotationOffset,FQuat::Identity,Blend)*GroundedAnkleWorld.GetRotation()).GetNormalized());
        }
        ReleaseWeight = 1.-Blend;
        if (ReleaseSeconds >= ReleaseDurationSeconds)
        {
            bReleasing = false;
            bPlannedHandoff = false;
            TargetWorld = GroundedAnkleWorld;
            ReleaseWeight = 0.;
            Reason = TEXT("swing_recovery_complete");
        }
    }
    CorrectionCm = FVector::Distance(TargetWorld.GetLocation(), GroundedAnkleWorld.GetLocation());
    RotationCorrectionDegrees = G1PlantAngleDegrees(TargetWorld.GetRotation(), GroundedAnkleWorld.GetRotation());
    return TargetWorld;
}

void FReplayRobotPlantLock::ReportSolve(const FTransform& SolvedWorld)
{
    if (SolvedWorld.ContainsNaN())
    {
        bSolveReported = false;
        bLockSatisfied = false;
        return;
    }
    ActualWorld = SolvedWorld;
    bSolveReported = true;
    PositionErrorCm = FVector::Distance(TargetWorld.GetLocation(), SolvedWorld.GetLocation());
    OrientationErrorDegrees = G1PlantAngleDegrees(TargetWorld.GetRotation(), SolvedWorld.GetRotation());
    bLockSatisfied = bLocked && PositionErrorCm <= .1 && OrientationErrorDegrees <= .1;
}

TSharedRef<FJsonObject> FReplayRobotPlantLock::Status() const
{
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    Result->SetBoolField(TEXT("locked"), bLocked);
    Result->SetBoolField(TEXT("new_contact_allowed"), bNewContactAllowed);
    Result->SetBoolField(TEXT("releasing"), bReleasing);
    Result->SetBoolField(TEXT("captured_this_update"), bCapturedThisUpdate);
    Result->SetBoolField(TEXT("solve_reported"), bSolveReported);
    Result->SetBoolField(TEXT("lock_satisfied"), bLockSatisfied);
    Result->SetBoolField(TEXT("full_lock_applied"), bLockSatisfied);
    Result->SetNumberField(TEXT("weight"), bLocked ? 1. : ReleaseWeight);
    Result->SetNumberField(TEXT("support_seconds"), SupportSeconds);
    Result->SetNumberField(TEXT("release_seconds"), ReleaseSeconds);
    Result->SetNumberField(TEXT("release_duration_seconds"), ReleaseDurationSeconds);
    Result->SetNumberField(TEXT("correction_cm"), CorrectionCm);
    Result->SetNumberField(TEXT("rotation_correction_degrees"), RotationCorrectionDegrees);
    Result->SetNumberField(TEXT("raw_gap_velocity_cm_s"), GapVelocity);
    Result->SetNumberField(TEXT("capture_gap_cm"), CapturedGap);
    Result->SetNumberField(TEXT("support_min_gap_cm"), SupportMinGap);
    Result->SetBoolField(TEXT("heel_signal_valid"), bHeelSignalValid);
    Result->SetBoolField(TEXT("heel_lift_signal"), bHeelLiftSignal);
    Result->SetNumberField(TEXT("raw_ankle_sole_height_cm"), AnkleSoleHeight);
    Result->SetNumberField(TEXT("raw_toe_down_degrees"), ToeDownDegrees);
    Result->SetNumberField(TEXT("raw_toe_down_velocity_degrees_s"), ToeDownVelocity);
    Result->SetNumberField(TEXT("support_min_ankle_sole_height_cm"), SupportMinAnkleSoleHeight);
    Result->SetNumberField(TEXT("support_min_toe_down_degrees"), SupportMinToeDownDegrees);
    Result->SetNumberField(TEXT("heel_height_rise_cm"), HeelHeightRise);
    Result->SetNumberField(TEXT("heel_angle_rise_degrees"), HeelAngleRise);
    Result->SetNumberField(TEXT("heel_lift_candidate_seconds"), HeelLiftCandidateSeconds);
    Result->SetNumberField(TEXT("heel_lift_candidate_frames"), HeelLiftCandidateFrames);
    Result->SetNumberField(TEXT("position_error_cm"), PositionErrorCm);
    Result->SetNumberField(TEXT("orientation_error_degrees"), OrientationErrorDegrees);
    Result->SetStringField(TEXT("reason"), Reason);
    G1PlantAddVector(Result, TEXT("anchor_position_world"), AnchorWorld.GetLocation());
    G1PlantAddRotation(Result, TEXT("anchor_rotation_world"), AnchorWorld.GetRotation());
    G1PlantAddVector(Result, TEXT("target_position_world"), TargetWorld.GetLocation());
    G1PlantAddRotation(Result, TEXT("target_rotation_world"), TargetWorld.GetRotation());
    G1PlantAddVector(Result, TEXT("actual_position_world"), ActualWorld.GetLocation());
    G1PlantAddRotation(Result, TEXT("actual_rotation_world"), ActualWorld.GetRotation());
    G1PlantAddVector(Result, TEXT("raw_actor_local_velocity_cm_s"), RawLocalVelocity);
    return Result;
}

void FReplayRobotPlantLock::AdoptSupport(const FTransform& Pose,float RawGap)
{
    Reset();bPlannedHandoff=true;bLocked=true;AnchorWorld=TargetWorld=ActualWorld=Pose;
    PreviousGap=CapturedGap=SupportMinGap=RawGap;bHasPreviousGap=true;
    ReleaseWeight=1.;Reason=TEXT("planned_step_handoff");
}
