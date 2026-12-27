#include "ReplayFootPlantLock.h"
#include "Dom/JsonObject.h"

namespace
{
double SmoothUnit(double Value)
{
    const double T = FMath::Clamp(Value, 0., 1.);
    return T*T*T*(T*(T*6.-15.)+10.);
}
double AngleDegrees(const FQuat& A, const FQuat& B)
{
    return FMath::RadiansToDegrees(A.GetNormalized().AngularDistance(B.GetNormalized()));
}
void AddVector(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FVector& Value)
{
    TArray<TSharedPtr<FJsonValue>> A;
    A.Add(MakeShared<FJsonValueNumber>(Value.X));
    A.Add(MakeShared<FJsonValueNumber>(Value.Y));
    A.Add(MakeShared<FJsonValueNumber>(Value.Z));
    Json->SetArrayField(Key, A);
}
void AddRotation(TSharedRef<FJsonObject> Json, const TCHAR* Key, const FQuat& Value)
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

void FReplayFootPlantLock::Reset() { *this = FReplayFootPlantLock(); }

void FReplayFootPlantLock::ReleaseUnsettledContact(const FTransform& LastContactPose, const FTransform* CurrentPose)
{
    TargetWorld = LastContactPose;
    BeginRelease(CurrentPose ? *CurrentPose : LastContactPose, TEXT("landing_cancelled"));
    bExternalReleasePending = true;
}

void FReplayFootPlantLock::BeginRelease(const FTransform& CurrentPose, const TCHAR* Why)
{
    bLocked = false;
    bReleasing = true;
    ReleaseFromWorld = TargetWorld;
    ReleaseSeconds = 0.;
    // A larger accumulated placement difference gets more swing time. This
    // interpolates from the last stationary pose, so the first unlocked frame
    // does not immediately inherit the moving animation's foot velocity.
    const double Distance = FVector::Distance(ReleaseFromWorld.GetLocation(), CurrentPose.GetLocation());
    const double Angle = AngleDegrees(ReleaseFromWorld.GetRotation(), CurrentPose.GetRotation());
    ReleaseDurationSeconds = FMath::Clamp(.18 + FMath::Max(Distance/300., Angle/900.), .18, .32);
    RotationReleaseDurationSeconds = ReleaseDurationSeconds;
    if(bPreserveAuthoredSwing)
    {
        // Decay the placement offset, not the moving animation itself. Give a
        // displaced foot enough swing time rather than compressing it into .16s.
        ReleaseDurationSeconds=FMath::Clamp(.24+Distance/250.,.24,.40);
    }
    ReleaseWeight = RotationReleaseWeight = 1.;
    ContactCandidateSeconds = 0.;
    Reason = Why;
}

FTransform FReplayFootPlantLock::UpdatePose(const FTransform& GroundedAnkleWorld,
    float RawGap, float OtherGap, float DeltaSeconds, bool bOtherSupporting,
    const FVector* RawAnkleInActor, float RawAnkleSoleHeight, float RawToeDownDegrees, bool bReadyForFullPlant, bool bConfirmedSurfaceContact, bool bAuthoredAnkleRising,const FTransform* AuthoredSwingPose)
{
    bCapturedThisUpdate = false;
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
    LastDeltaSeconds=Dt;
    const FVector AuthoredPosition=AuthoredSwingPose?AuthoredSwingPose->GetLocation():GroundedAnkleWorld.GetLocation();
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

    bool bJustReleased = bExternalReleasePending;
    bExternalReleasePending = false;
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
        LiftCandidateSeconds=(bHandoffLift||bClearLift)?LiftCandidateSeconds+Dt:0.;
        // One raw sole rebound must not turn a stationary contact into swing.
        const bool bConfirmedAnkleLift=bAuthoredAnkleRising&&(bHandoffLift||bClearLift);
        // Human toe-off can raise the ankle and heel while the toe remains the
        // lowest point and moves downward. Independent authored ascent plus
        // accumulated heel roll identifies that departure without a sole-gap rise.
        const bool bConfirmedToeOff=bAuthoredAnkleRising && bHeelSignalValid
            && HeelHeightRise>.75 && HeelAngleRise>1.5 && ToeDownVelocity>18.;
        if (bHeelLift || bConfirmedToeOff || bConfirmedAnkleLift || LiftCandidateSeconds>=.04 || bAlreadyAirborne)
        {
            BeginRelease(GroundedAnkleWorld, (bHeelLift||bConfirmedToeOff) ? TEXT("animation_heel_lift") :
                (bHandoffLift ? TEXT("animation_lift_handoff") : TEXT("animation_lift")));
            // Explicit authored ankle ascent is a normal swing, not a failed
            // contact recovery. Do not spend a large part of that swing catching
            // up from a static anchor and force the pelvis to follow it.
            // Position may catch the authored swing earlier, but do not
            // compress an accumulated heading correction into that time.
            if(bAuthoredAnkleRising && !bPreserveAuthoredSwing) ReleaseDurationSeconds=.16;
            bJustReleased = true;
        }
    }

    if (!bLocked && !bReleasing)
    {
        // Require a brief low, non-rising interval. A low foot already swinging
        // upward is not support. Do not infer support from the corrected foot,
        // nor release because the route/solver has accumulated a large error.
        const bool bContactCandidate = RawGap <= 3.f && RawGap <= OtherGap+.65f
            && GapVelocity <= 8. && !bHeelLiftSignal;
        ContactCandidateSeconds = bContactCandidate ? ContactCandidateSeconds+Dt : 0.;
        // A caller may already have observed two achieved, flat contact frames.
        // Do not restart raw-gap confirmation after that independent contact test.
        if (bReadyForFullPlant && !bHeelLiftSignal && (bConfirmedSurfaceContact || ContactCandidateSeconds >= .04))
        {
            bLocked = true;
            AnchorWorld = GroundedAnkleWorld;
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
            SupportSeconds = LiftCandidateSeconds = 0.;
            ReleaseWeight = RotationReleaseWeight = 1.;
            ContactCandidateSeconds = 0.;
            bCapturedThisUpdate = true;
            Reason = TEXT("support_pose_captured");
        }
        else
        {
            TargetWorld = GroundedAnkleWorld;
            ReleaseWeight = RotationReleaseWeight = 0.;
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
        const double PositionBlend = SmoothUnit(ReleaseSeconds/ReleaseDurationSeconds);
        const double RotationBlend = SmoothUnit(ReleaseSeconds/RotationReleaseDurationSeconds);
        TargetWorld = GroundedAnkleWorld;
        TargetWorld.SetLocation(FMath::Lerp(ReleaseFromWorld.GetLocation(), GroundedAnkleWorld.GetLocation(), PositionBlend));
        if(bPreserveAuthoredSwing)
        {
            if(bJustReleased)
            {
                // Use the unplanted input history, not yesterday's stationary
                // landing target, when estimating the source swing velocity.
                ReleaseOffset=ReleaseFromWorld.GetLocation()-AuthoredPosition;
                const FVector AuthoredVelocity=bHasGroundedHistory?
                    (AuthoredPosition-PreviousGroundedPosition)/Dt:FVector::ZeroVector;
                ReleaseOffsetVelocity=(bHasActualHistory?ActualVelocity:FVector::ZeroVector)-AuthoredVelocity;
                ReleaseDurationSeconds=FMath::Clamp(.24+ReleaseOffset.Size()/250.,.24,.40);
            }
            const double U=FMath::Clamp(ReleaseSeconds/ReleaseDurationSeconds,0.,1.);
            // Cubic Hermite correction: current authored motion plus a fixed
            // offset with matched initial velocity and zero final offset/velocity.
            const double H00=2.*U*U*U-3.*U*U+1.;
            const double H10=U*U*U-2.*U*U+U;
            TargetWorld.SetLocation(AuthoredPosition+ReleaseOffset*H00+
                ReleaseOffsetVelocity*(ReleaseDurationSeconds*H10));
        }
        TargetWorld.SetRotation(FQuat::Slerp(ReleaseFromWorld.GetRotation(), GroundedAnkleWorld.GetRotation(), RotationBlend).GetNormalized());
        ReleaseWeight = 1.-PositionBlend;
        RotationReleaseWeight = 1.-RotationBlend;
        if (ReleaseSeconds >= FMath::Max(ReleaseDurationSeconds, RotationReleaseDurationSeconds))
        {
            bReleasing = false;
            TargetWorld = GroundedAnkleWorld;
            ReleaseWeight = RotationReleaseWeight = 0.;
            Reason = TEXT("swing_recovery_complete");
        }
    }
    CorrectionCm = FVector::Distance(TargetWorld.GetLocation(), GroundedAnkleWorld.GetLocation());
    RotationCorrectionDegrees = AngleDegrees(TargetWorld.GetRotation(), GroundedAnkleWorld.GetRotation());
    PreviousGroundedPosition=AuthoredPosition; bHasGroundedHistory=true;
    return TargetWorld;
}

void FReplayFootPlantLock::ReportSolve(const FTransform& SolvedWorld)
{
    if (SolvedWorld.ContainsNaN())
    {
        bSolveReported = false;
        bLockSatisfied = false;
        return;
    }
    ActualVelocity=bHasActualHistory?(SolvedWorld.GetLocation()-ActualWorld.GetLocation())/FMath::Max(LastDeltaSeconds,.001):FVector::ZeroVector;
    ActualWorld = SolvedWorld; bHasActualHistory=true;
    bSolveReported = true;
    PositionErrorCm = FVector::Distance(TargetWorld.GetLocation(), SolvedWorld.GetLocation());
    OrientationErrorDegrees = AngleDegrees(TargetWorld.GetRotation(), SolvedWorld.GetRotation());
    bLockSatisfied = bLocked && PositionErrorCm <= .1 && OrientationErrorDegrees <= .1;
}

TSharedRef<FJsonObject> FReplayFootPlantLock::Status() const
{
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    Result->SetBoolField(TEXT("locked"), bLocked);
    Result->SetBoolField(TEXT("releasing"), bReleasing);
    Result->SetBoolField(TEXT("preserve_authored_swing"),bPreserveAuthoredSwing);
    Result->SetBoolField(TEXT("captured_this_update"), bCapturedThisUpdate);
    Result->SetBoolField(TEXT("solve_reported"), bSolveReported);
    Result->SetBoolField(TEXT("lock_satisfied"), bLockSatisfied);
    Result->SetBoolField(TEXT("full_lock_applied"), bLockSatisfied);
    Result->SetNumberField(TEXT("weight"), bLocked ? 1. : ReleaseWeight);
    Result->SetNumberField(TEXT("rotation_weight"), bLocked ? 1. : RotationReleaseWeight);
    Result->SetNumberField(TEXT("support_seconds"), SupportSeconds);
    Result->SetNumberField(TEXT("release_seconds"), ReleaseSeconds);
    Result->SetNumberField(TEXT("release_duration_seconds"), ReleaseDurationSeconds);
    Result->SetNumberField(TEXT("rotation_release_duration_seconds"), RotationReleaseDurationSeconds);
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
    AddVector(Result, TEXT("anchor_position_world"), AnchorWorld.GetLocation());
    AddRotation(Result, TEXT("anchor_rotation_world"), AnchorWorld.GetRotation());
    AddVector(Result, TEXT("target_position_world"), TargetWorld.GetLocation());
    AddRotation(Result, TEXT("target_rotation_world"), TargetWorld.GetRotation());
    AddVector(Result, TEXT("actual_position_world"), ActualWorld.GetLocation());
    AddRotation(Result, TEXT("actual_rotation_world"), ActualWorld.GetRotation());
    AddVector(Result, TEXT("raw_actor_local_velocity_cm_s"), RawLocalVelocity);
    return Result;
}
