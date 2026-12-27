#pragma once
#include "CoreMinimal.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"

struct FReplayCarryStep
{
    FVector SwingOffset;
    double SwingClearance;
    FVector PelvisBias;
    bool bPreserveAuthoredSwing = false;
    bool bNavigationContact = false;
    TOptional<FTransform> NavigationPlantAtEntry = {};
    FVector KneeAxisInParent[2] = {FVector::ZeroVector, FVector::ZeroVector};
};

// The route supplies heading; the planted sole supplies the centre of rotation.
// Offsets are world centimetres expressed in the ankle's rotation frame.
struct FReplayTransportPivot
{
    int32 Foot = INDEX_NONE;
    int32 Vertex = INDEX_NONE;
    FVector Anchor = FVector::ZeroVector;
    FTransform Captured = FTransform::Identity;
    FQuat CaptureHeading = FQuat::Identity;
    // A heel-to-toe roll can occur on a straight route. The constrained
    // quantity during this stance is the sole material point, not an ankle
    // frozen in 6D. Classify it from the command before any IK or readback.
    bool bMaterialPivot = false;
    bool bNewMaterialAnchor = false;
    FTransform Displayed[2];
    FVector PreviousCarryAnkle[2];
    bool bHasCarryAnkle[2] = {false, false};
    bool bHasDisplayed = false;
    FVector PelvisShift = FVector::ZeroVector;
    double StanceSeconds = 0.;
    double PreviousAuthoredHeight = 0.;
    double RollingWeight = 0.;
    double NavigationReserve = 0.;
    double CarryStandingLegLength = 0.;
    double CarryReachDemand = 0.;
    double CarryPlanarLimit = 0.;
    double CarryDropLimit = 0.;
    double CarryStepSeconds = 1./30.;
    FVector CarryPreviousShift = FVector::ZeroVector;
    FVector CarryPreviousVelocity = FVector::ZeroVector;
    FVector CarryVelocity = FVector::ZeroVector;
    TOptional<FVector> PreviousCarryHipCentre;
    FVector CarryTravelDirection = FVector::ZeroVector;

    static double CarryAnkleStepCm(double LegLength, double Dt)
    {
        return FMath::DegreesToRadians(300.) * LegLength * Dt;
    }

    void CheckCarryEntry(const FVector Hip[2], const FVector Knee[2], const FVector Ankle[2], double Dt,
                         const FReplayCarryStep* Step)
    {
        if (Foot != INDEX_NONE || !bHasDisplayed) return;
        // Navigation starts the swing from the last displayed shoe. The new
        // clip may change its pitch without moving the ankle far. Dropping
        // this pose would bypass both the tilt and translation rate limits.
        if (Step && Step->bNavigationContact) return;
        for (int32 Side = 0; Side < 2; ++Side)
        {
            const double LegLength = FVector::Distance(Hip[Side], Knee[Side])
                + FVector::Distance(Knee[Side], Ankle[Side]);
            const double TransferRange = 2. * CarryAnkleStepCm(LegLength, Dt);
            if (FVector::DistSquared(Ankle[Side], Displayed[Side].GetLocation()) > FMath::Square(TransferRange))
                return;
        }
        // A small change can already enter the ordinary swing. Only
        // acquire the previous displayed pose to recover a large discontinuity.
        bHasDisplayed = false;
    }

    static FQuat Level(const FQuat& Rotation, const FVector& LocalUp, const FVector& Normal)
    {
        return (FQuat::FindBetweenNormals(Rotation.RotateVector(LocalUp), Normal) * Rotation).GetNormalized();
    }

    // Project the two hip centres into the reachable spheres of their ankle
    // goals. The planted leg has priority when both goals cannot be reached.
    FVector ReachShift(const FVector Hip[2], const FVector Knee[2], const FVector Ankle[2],
        const FTransform Goals[2], int32 Support, double Dt)
    {
        PreviousCarryHipCentre.Reset();
        FVector Shift = PelvisShift * FMath::Exp(-10. * Dt);
        for (int32 Pass=0; Pass<4; ++Pass)
            for (int32 I : {1-Support, Support})
            {
                const double Reach = FVector::Distance(Hip[I], Knee[I])
                    + FVector::Distance(Knee[I], Ankle[I]) - .1;
                const FVector ToFoot = Goals[I].GetLocation() - Hip[I] - Shift;
                const double Distance = ToFoot.Size();
                if (Reach > 0. && Distance > Reach)
                    Shift += ToFoot * ((Distance - Reach) / Distance);
            }
        PelvisShift = Shift;
        return Shift;
    }

    FVector LimitCarryPelvis(const FVector& Wanted) const
    {
        FVector Bounded = FVector(Wanted.X, Wanted.Y, 0.).GetClampedToMaxSize(CarryPlanarLimit);
        Bounded.Z = FMath::Clamp(Wanted.Z, -CarryDropLimit, .08*CarryStandingLegLength);
        FVector DesiredVelocity=((Bounded-CarryPreviousShift)/CarryStepSeconds)
            .GetClampedToMaxSize(.95*CarryStandingLegLength);
        if (FVector::DotProduct(CarryPreviousShift, CarryTravelDirection) < 0.)
        {
            // Releasing a backward stance correction adds speed on top of
            // the nominal route. Ease that release so the next swing can
            // pass under the pelvis before the body pulls away again.
            const double Settle = FMath::SmoothStep(0., .18, StanceSeconds);
            const double ReleaseSpeed = FMath::Lerp(.25, .95, Settle) * CarryStandingLegLength;
            const double ExtraSpeed = FVector::DotProduct(DesiredVelocity, CarryTravelDirection);
            DesiredVelocity -= CarryTravelDirection * FMath::Max(0., ExtraSpeed - ReleaseSpeed);
        }
        const FVector Velocity=CarryPreviousVelocity+(DesiredVelocity-CarryPreviousVelocity)
            .GetClampedToMaxSize(10.*CarryStandingLegLength*CarryStepSeconds);
        const FVector Shift=CarryPreviousShift+Velocity*CarryStepSeconds;
        // Preserve the rate bound as the reachable region shrinks after a
        // handoff. The previous display pose must stay feasible while easing.
        FVector Result=FVector(Shift.X,Shift.Y,0.).GetClampedToMaxSize(
            FMath::Max(CarryPlanarLimit,CarryPreviousShift.Size2D()));
        Result.Z=FMath::Clamp(Shift.Z,FMath::Min(-CarryDropLimit,CarryPreviousShift.Z),.08*CarryStandingLegLength);
        return Result;
    }

    void RememberCarryPelvis(const FVector& Shift)
    {
        PelvisShift=Shift;
        CarryVelocity=(Shift-CarryPreviousShift)/CarryStepSeconds;
    }
    static double CarrySwingFloorRoom(const FTransform& Ankle, const TArray<FVector>& Sole,
        const FVector& Floor, const FVector& Normal)
    {
        if (Sole.IsEmpty()) return 0.;
        double Gap = TNumericLimits<double>::Max();
        for (const FVector& Local : Sole)
            Gap = FMath::Min(Gap, FVector::DotProduct(Ankle.GetLocation() + Ankle.GetRotation().RotateVector(Local)
                - Floor, Normal));
        return FMath::Max(0., Gap - .15);
    }

    static FVector ProjectCarrySwingXY(const FVector& Planar, const FVector& Previous, const FVector& Normal,
        double MinimumRadius, double MaximumRadius, double StepLimit)
    {
        const double Distance = Planar.Size(), PreviousRadius = Previous.Size();
        FVector Direction = Distance > UE_SMALL_NUMBER ? Planar / Distance : Previous.GetSafeNormal();
        if (Direction.IsNearlyZero())
        {
            FVector Across;
            Normal.FindBestAxisVectors(Direction, Across);
        }
        const FVector Reachable = Direction * FMath::Clamp(Distance, MinimumRadius, MaximumRadius);
        if (FVector::Dist(Reachable, Previous) <= StepLimit) return Reachable;

        const FVector Continuous = Previous + (Planar - Previous).GetClampedToMaxSize(StepLimit);
        const double ContinuousRadius = Continuous.Size();
        if (ContinuousRadius >= MinimumRadius && ContinuousRadius <= MaximumRadius) return Continuous;

        // If neither projection alone satisfies both constraints, the
        // closest target is where the reach boundary and the step disk meet.
        const double Radius = ContinuousRadius < MinimumRadius ? MinimumRadius : MaximumRadius;
        if (PreviousRadius <= UE_SMALL_NUMBER) return Direction * Radius;
        const FVector Along = Previous / PreviousRadius;
        if (FMath::Abs(PreviousRadius - Radius) >= StepLimit) return Along * Radius;
        const double X = FMath::Clamp((FMath::Square(Radius) + FMath::Square(PreviousRadius)
            - FMath::Square(StepLimit)) / (2. * PreviousRadius), -Radius, Radius);
        const FVector Across = FVector::CrossProduct(Normal, Along);
        const double Y = FMath::Sqrt(FMath::Max(0., FMath::Square(Radius) - FMath::Square(X)));
        return X * Along + (FVector::DotProduct(Planar, Across) >= 0. ? Y : -Y) * Across;
    }

    static void FitCarrySwing(const FVector& Hip, const FVector2D& Reach, const FVector& Normal,
        const FVector& PreviousAnkle, FTransform& Swing, double PlanarStepLimit = TNumericLimits<double>::Max(),
        double RoomAboveFloor = 0.)
    {
        const FVector Offset = Swing.GetLocation() - Hip;
        const FVector Planar = FVector::VectorPlaneProject(Offset, Normal);
        const FVector Previous = FVector::VectorPlaneProject(PreviousAnkle - Hip, Normal);
        double Height = FVector::DotProduct(Offset, Normal);
        if (Height < 0. && RoomAboveFloor > 0.)
        {
            const FVector Next = Previous + (Planar - Previous).GetClampedToMaxSize(PlanarStepLimit);
            const double ReachHeight = FMath::Sqrt(FMath::Max(0., FMath::Square(Reach.X) - Next.SizeSquared()));
            // Use available lift to pass under the hip when the knee cannot
            // flex fast enough. The sole can descend only as far as the
            // measured terrain allows.
            Height = FMath::Max(Height - RoomAboveFloor, FMath::Min(Height, -ReachHeight));
        }
        const auto PlanarReach = [Height](double Length) {
            return FMath::Sqrt(FMath::Max(0., FMath::Square(Length) - FMath::Square(Height)));
        };
        const FVector Target = ProjectCarrySwingXY(Planar, Previous, Normal,
            PlanarReach(Reach.X), PlanarReach(Reach.Y), PlanarStepLimit);
        Swing.SetLocation(Hip + Target + Height * Normal);
    }

    static FVector CarryReachCorrection(const FVector& Offset, double Reach)
    {
        const double Distance = Offset.Size();
        if (Distance <= Reach) return FVector::ZeroVector;

        // Minimize translation with a higher cost for lowering the pelvis.
        constexpr double VerticalCost = 3.;
        double Low = 0., High = VerticalCost * (Distance / Reach - 1.);
        for (int32 Iteration = 0; Iteration < 14; ++Iteration)
        {
            const double Multiplier = (Low + High) * .5;
            const FVector Remaining(Offset.X / (1. + Multiplier), Offset.Y / (1. + Multiplier),
                Offset.Z * VerticalCost / (VerticalCost + Multiplier));
            if (Remaining.SizeSquared() > FMath::Square(Reach))
                Low = Multiplier;
            else
                High = Multiplier;
        }
        return FVector(Offset.X * High / (1. + High), Offset.Y * High / (1. + High),
            Offset.Z * High / (VerticalCost + High));
    }

    static FVector FitCarryStanceDemand(const FVector& Offset, double Reach,
        const FVector& Demand, double PlanarLimit)
    {
        const FVector Planar(Demand.X, Demand.Y, 0.);
        if (Planar.SizeSquared() <= FMath::Square(PlanarLimit)) return Demand;

        const FVector BoundedPlanar = Planar.GetClampedToMaxSize(PlanarLimit);
        const double RemainingPlanarSquared = FVector::DistSquaredXY(Offset, BoundedPlanar);
        const double VerticalReach = FMath::Sqrt(FMath::Max(0., FMath::Square(Reach) - RemainingPlanarSquared));
        // Spend the available vertical range when horizontal translation
        // alone would leave the fixed support point beyond the leg.
        const double Height = FMath::Clamp(Demand.Z, Offset.Z - VerticalReach, Offset.Z + VerticalReach);
        return BoundedPlanar + FVector(0., 0., Height);
    }

    FVector CarryReachShift(const FVector Hip[2], const FVector Knee[2], const FVector Ankle[2],
        FTransform Goals[2], int32 Support, double Dt, const FReplayCarryStep* SwingStep=nullptr,
        const FVector2D* ReachLimitCm=nullptr, const FVector& SwingNormal=FVector::UpVector,
        double SwingFloorRoom=0.)
    {
        const auto LegLength = [&](int32 Side) {
            return FVector::Distance(Hip[Side], Knee[Side]) + FVector::Distance(Knee[Side], Ankle[Side]);
        };
        CarryStandingLegLength = LegLength(Support);
        CarryPreviousShift = PelvisShift;
        CarryPreviousVelocity=CarryVelocity;
        CarryStepSeconds=FMath::Max(Dt,.001);
        const double Reach = FMath::Max(.1, ReachLimitCm
            ? FMath::Min(ReachLimitCm[Support].Y, CarryStandingLegLength - .4) : CarryStandingLegLength - .4);
        const int32 Swing = 1-Support;
        const double SwingLegLength = LegLength(Swing);
        const double SwingLength = SwingLegLength - 1.;
        const double SwingReach = FMath::Max(.1, ReachLimitCm ? FMath::Min(ReachLimitCm[Swing].Y, SwingLength) : SwingLength);
        const double SwingMinimum = ReachLimitCm ? ReachLimitCm[Swing].X : 0.;
        const FVector Need = Goals[Support].GetLocation() - Hip[Support];
        FVector Demand = CarryReachCorrection(Need, Reach);
        CarryReachDemand = Demand.Size();
        const bool bPlannedSwing = SwingStep && !SwingStep->bPreserveAuthoredSwing;
        const double ReachPressure = bPlannedSwing ? FMath::SmoothStep(
            .08 * CarryStandingLegLength, .28 * CarryStandingLegLength, CarryReachDemand) : 0.;
        // Near full extension the torso needs more freedom to stay between
        // the planted shoe and the impending touchdown.
        CarryPlanarLimit = (.22 + .12 * ReachPressure) * CarryStandingLegLength;
        CarryDropLimit = (.10 + .055 * ReachPressure) * CarryStandingLegLength;
        if (bPlannedSwing)
        {
            const FVector BiasDirection = SwingStep->PelvisBias.GetSafeNormal();
            const double Deficit = SwingStep->PelvisBias.Size() - FVector::DotProduct(Demand, BiasDirection);
            Demand += BiasDirection * FMath::Max(0., Deficit);
        }
        Demand = FitCarryStanceDemand(Need, Reach, Demand, CarryPlanarLimit);
        const double Follow = 1. - FMath::Exp(-24. * Dt);
        const FVector HipCentre = (Hip[0] + Hip[1]) * .5;
        const FVector HipStep = HipCentre - PreviousCarryHipCentre.Get(HipCentre);
        CarryTravelDirection = HipStep.Size2D() > .20 * CarryStandingLegLength * CarryStepSeconds
            ? HipStep.GetSafeNormal2D() : FVector::ZeroVector;
        PreviousCarryHipCentre = HipCentre;
        FVector NextShift = FMath::Lerp(PelvisShift, Demand, Follow);
        if (SwingStep && SwingStep->bNavigationContact)
        {
            // Tracking the previous correction can put the plant outside
            // the current knee range. Project onto the reachable shell
            // before applying speed and acceleration limits to the pelvis.
            const double MinReach = ReachLimitCm ? ReachLimitCm[Support].X : 0.;
            const FVector Remaining = Need - NextShift;
            if (Remaining.SizeSquared() < FMath::Square(MinReach))
                NextShift -= Remaining.GetSafeNormal() * (MinReach - Remaining.Size());
            else
                NextShift += CarryReachCorrection(Remaining, FMath::Max(MinReach, Reach));
            NextShift = FitCarryStanceDemand(Need, FMath::Max(MinReach, Reach), NextShift, CarryPlanarLimit);
        }
        RememberCarryPelvis(LimitCarryPelvis(NextShift));
        const double SwingPlanarStep = CarryAnkleStepCm(SwingLegLength, CarryStepSeconds);
        FitCarrySwing(Hip[Swing] + PelvisShift, FVector2D(SwingMinimum, FMath::Max(SwingMinimum, SwingReach)),
            SwingNormal, bHasDisplayed ? Displayed[Swing].GetLocation() : Ankle[Swing], Goals[Swing],
            bHasDisplayed ? SwingPlanarStep : TNumericLimits<double>::Max(),
            FMath::Max(0., SwingFloorRoom - NavigationReserve));
        return PelvisShift;
    }

    static void MovePelvis(UPoseableMeshComponent* Mesh, int32 Bone, const FVector& Delta)
    {
        const auto* Asset = CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
        const int32 Parent = Asset->GetRefSkeleton().GetParentIndex(Bone);
        const FTransform ParentWorld = Parent == INDEX_NONE ? Mesh->GetComponentTransform()
            : Mesh->GetSocketTransform(Mesh->GetBoneName(Parent), RTS_World);
        Mesh->BoneSpaceTransforms[Bone].AddToTranslation(ParentWorld.InverseTransformVector(Delta));
        Mesh->MarkRefreshTransformDirty();
        Mesh->RefreshBoneTransforms();
    }

    FTransform Target(int32 Side, int32 Support, const FTransform& Authored,
        const TArray<FVector>& Sole, const FVector& LocalUp, const FVector& Floor, const FVector& Normal,
        const FQuat& Heading, double Dt, bool bSettleSwing=false, const FReplayCarryStep* SwingStep=nullptr,
        bool bCarryTransport=false, bool bReleasing=false, const FVector* AuthoredCarryAnkles=nullptr)
    {
        if (Sole.IsEmpty()) return Authored;
        const bool bNavigation = bCarryTransport && SwingStep && SwingStep->bNavigationContact;
        // An existing load-bearing sole remains planted at the mode boundary,
        // even when the next raw sample is close enough for a free swing.
        const bool bHeld = bNavigation && Foot == INDEX_NONE && Side == Support
            && SwingStep->NavigationPlantAtEntry.IsSet();
        const FTransform Prior = bHeld ? SwingStep->NavigationPlantAtEntry.GetValue()
            : (bHasDisplayed ? Displayed[Side] : Authored);
        double PlanarAdvance = 0.;
        double AuthoredAdvance = 0.;
        if (bCarryTransport)
        {
            const FVector Ankle = AuthoredCarryAnkles ? AuthoredCarryAnkles[Side] : Authored.GetLocation();
            if (bHasCarryAnkle[Side])
            {
                const FVector Advance = Ankle - PreviousCarryAnkle[Side];
                AuthoredAdvance = Advance.Size();
                PlanarAdvance = FVector::VectorPlaneProject(Advance, Normal).Size();
            }
            PreviousCarryAnkle[Side] = Ankle;
        }
        bHasCarryAnkle[Side] = bCarryTransport;
        const auto Point = [](const FTransform& Pose, const FVector& Local) {
            return Pose.GetLocation() + Pose.GetRotation().RotateVector(Local);
        };
        const auto MinGap = [&](const FTransform& Pose) {
            double Gap = TNumericLimits<double>::Max();
            for (const FVector& Local : Sole)
                Gap = FMath::Min(Gap, FVector::DotProduct(Point(Pose, Local) - Floor, Normal));
            return Gap;
        };
        FTransform Target = Authored;
        if (Side == Support)
        {
            const auto LowestVertex = [&](const FQuat& Rotation) {
                int32 Lowest = 0;
                for (int32 I = 1; I < Sole.Num(); ++I)
                    if (FVector::DotProduct(Rotation.RotateVector(Sole[I]-Sole[Lowest]), Normal) < 0.)
                        Lowest = I;
                return Lowest;
            };
            const bool bNewStance = Foot != Side || !Sole.IsValidIndex(Vertex);
            bNewMaterialAnchor = bNewStance;
            if (bNewStance) bMaterialPivot = false;
            const double AuthoredHeight = FVector::DotProduct(Authored.GetLocation()-Floor, Normal);
            if (bNewStance)
            {
                Foot = Side;
                Captured = Prior;
                CaptureHeading = Heading;
                Vertex = LowestVertex(Prior.GetRotation());
                Anchor = Point(Prior, Sole[Vertex]);
                StanceSeconds = 0.;
                PreviousAuthoredHeight = AuthoredHeight;
                RollingWeight = 0.;
            }
            else
                StanceSeconds += Dt;
            FQuat Swing, Twist;
            (Heading * CaptureHeading.Inverse()).ToSwingTwist(Normal, Swing, Twist);
            const FQuat TurnedCapture = (Twist * Captured.GetRotation()).GetNormalized();
            const FQuat Flat = Level(TurnedCapture, LocalUp, Normal);
            const double Settle = FMath::SmoothStep(0., .14, StanceSeconds);

            // Load the sole after heel/toe contact. Follow an authored roll only
            // when the ankle rises during stance, as it does ahead of push-off.
            // A captured toe-down orientation is not a full-stance target.
            const double RiseRate = (AuthoredHeight - PreviousAuthoredHeight) / FMath::Max(.001, Dt);
            PreviousAuthoredHeight = AuthoredHeight;
            const double Roll = .7 * FMath::SmoothStep(4., 20., RiseRate) * Settle;
            RollingWeight = FMath::Lerp(RollingWeight, Roll, 1.-FMath::Exp(-18.*Dt));
            const FQuat AuthoredFlat = Level(Authored.GetRotation(), LocalUp, Normal);
            const FQuat AuthoredRoll = (AuthoredFlat.Inverse()*Authored.GetRotation()).GetNormalized();
            const FQuat Rolled = Flat * FQuat::Slerp(FQuat::Identity, AuthoredRoll, RollingWeight);
            // While navigation assigns the load to this shoe, the source
            // ankle rising is not proof of a transfer. Settle about the
            // measured anchor under the existing angular velocity budget.
            const FQuat Desired = bNavigation ? Flat : FQuat::Slerp(TurnedCapture, Rolled, Settle).GetNormalized();
            const double TiltStep = Prior.GetRotation().AngularDistance(Desired);
            const FQuat Rotation = FQuat::Slerp(Prior.GetRotation(), Desired,
                FMath::Min(1., FMath::DegreesToRadians(275.) * Dt / FMath::Max(.001, TiltStep))).GetNormalized();

            // Roll about the next material patch when the original point is
            // lifted away from the terrain. Acquire it where it was displayed,
            // so changing contact does not snap the ankle to an authored point.
            const int32 Lowest = LowestVertex(Rotation);
            if (FVector::DotProduct(Rotation.RotateVector(Sole[Vertex]-Sole[Lowest]), Normal) > .55)
            {
                Vertex = Lowest;
                Anchor = Point(Prior, Sole[Vertex]);
                bNewMaterialAnchor = true;
                bMaterialPivot = true;
            }
            bMaterialPivot |= FMath::RadiansToDegrees(Rotation.AngularDistance(Captured.GetRotation())) > .1
                || FMath::RadiansToDegrees(Heading.AngularDistance(CaptureHeading)) > .1;
            Target.SetRotation(Rotation);
            Target.SetLocation(Anchor - Rotation.RotateVector(Sole[Vertex]));
            Target.AddToTranslation(Normal * (.15 - MinGap(Target)));
        }
        else
        {
            // Keep the outgoing shoe where it was displayed on the transfer
            // frame. The following swing starts from that contact.
            NavigationReserve = 0.;
            if (bCarryTransport && bReleasing && bHasDisplayed)
                return Prior;
            if (bNavigation || (SwingStep && !SwingStep->bPreserveAuthoredSwing))
            {
                FVector Centre = FVector::ZeroVector;
                for (const FVector& Local : Sole) Centre += Local;
                Centre /= Sole.Num();
                const FQuat Flat = Level(Authored.GetRotation(), LocalUp, Normal);
                double Clearance = SwingStep->SwingClearance;
                double RollBlend = FMath::SmoothStep(0., 5., Clearance);
                if (bNavigation)
                {
                    FBox Surface(ForceInit);
                    for (const FVector& Local : Sole) Surface += Local;
                    const double Span = FMath::Max(.01, Surface.GetSize().Size());
                    if (SwingStep->bPreserveAuthoredSwing)
                    {
                        if (AuthoredCarryAnkles && !bSettleSwing) Target.SetLocation(AuthoredCarryAnkles[Side]);
                        // An unplanned swing can have a persistent clearance
                        // hint even after motion stops. Fade it at both ends.
                        const double Moving = FMath::SmoothStep(.25, 1.5,
                            PlanarAdvance / (Span * FMath::Max(.001, Dt)));
                        const double Lift = Clearance > 0. ? Clearance : .10 * Span;
                        Clearance = Moving * FMath::Max(Lift, MinGap(Target) - .15);
                    }
                    if (bSettleSwing) Clearance = 0.;
                    if (!bSettleSwing && SwingStep->bPreserveAuthoredSwing && bHasDisplayed)
                    {
                        // Clear a passing ankle only during free swing. A
                        // requested landing must converge to the floor.
                        const FVector Advance=Target.GetLocation()+SwingStep->SwingOffset-Prior.GetLocation();
                        const double Speed=FVector::VectorPlaneProject(Advance,Normal).Size()/FMath::Max(Dt,.001);
                        Clearance=FMath::Max(Clearance,.09*Span*FMath::SmoothStep(.55,2.4,Speed/Span));
                    }
                    // The reach projection may trade surplus lift for knee
                    // feasibility but should not tow a moving toe on the floor.
                    NavigationReserve = FMath::Min(.05 * Span, Clearance);
                    const double Tilt = Flat.AngularDistance(Authored.GetRotation());
                    RollBlend = FMath::Min(1., FMath::Atan2(Clearance, Span) / FMath::Max(.001, Tilt));
                }
                const FQuat Desired = FQuat::Slerp(Flat, Authored.GetRotation(), RollBlend).GetNormalized();
                const double Angle = Prior.GetRotation().AngularDistance(Desired);
                const FQuat Rotation = FQuat::Slerp(Prior.GetRotation(), Desired,
                    FMath::Min(1., FMath::DegreesToRadians(275.) * Dt / FMath::Max(.001, Angle))).GetNormalized();
                const FVector RollOffset = Authored.GetRotation().RotateVector(Centre) - Rotation.RotateVector(Centre);
                Target.SetRotation(Rotation);
                Target.AddToTranslation(SwingStep->SwingOffset + FVector(RollOffset.X, RollOffset.Y, 0.));
                Target.AddToTranslation(Normal * (.15 + Clearance - MinGap(Target)));
                if (!SwingStep->bPreserveAuthoredSwing) return Target;
            }
            if (!bNavigation && bCarryTransport && AuthoredCarryAnkles && !bSettleSwing)
                Target.SetLocation(AuthoredCarryAnkles[Side]);
            if (!bNavigation && SwingStep && SwingStep->bPreserveAuthoredSwing && !bSettleSwing)
                Target.AddToTranslation(SwingStep->SwingOffset);
            if(!bNavigation && bSettleSwing)
            {
                // The contact selector has seen the step advance. Let the
                // shoe approach the floor so it can actually take weight.
                Target.SetRotation(Level(Target.GetRotation(),LocalUp,Normal));
                Target.AddToTranslation(Normal*(.15-MinGap(Target)));
            }
            FBox Bounds(ForceInit);
            double Travel = 0.;
            for (const FVector& Local : Sole)
            {
                Bounds += Local;
                Travel = FMath::Max(Travel, FVector::Dist(Point(Prior,Local), Point(Target,Local)));
            }
            const double Length = Bounds.GetSize().Size();
            const double SoleLimit = 6. * Length * Dt;
            const double AuthoredLimit = FMath::Max(SoleLimit, FMath::Min(
                1.25 * AuthoredAdvance, CarryAnkleStepCm(CarryStandingLegLength, Dt)));
            // A fast authored ankle can be below the floor while the
            // displayed sole is just leaving its plant. Keep the navigation
            // stride budget until both ends of the swing segment clear the
            // floor, then restore authored speed through the lift arc.
            const double Limit = bNavigation
                ? FMath::Lerp(SoleLimit, AuthoredLimit, FMath::SmoothStep(.05 * Length, .22 * Length,
                    FMath::Min(MinGap(Prior), MinGap(Target)) - .15))
                : AuthoredLimit;
            const double Amount = FMath::Min(1., Limit / FMath::Max(Travel, .001));
            const double Stride = FMath::Clamp(FVector::DistXY(Prior.GetLocation(),
                Target.GetLocation()) / FMath::Max(Limit, .001), 0., 1.);
            if(!bNavigation && !bSettleSwing)
                Target.AddToTranslation(Normal * FMath::Max(0., .15 + .10 * Length * Stride - MinGap(Target)));
            const FTransform Raised = Target;
            Target.Blend(Prior, Raised, Amount);
            // Blending from the incoming pose can reintroduce penetration
            // even if the requested swing endpoint cleared the ground.
            if (bNavigation)
                Target.AddToTranslation(Normal * FMath::Max(0., .15 + NavigationReserve - MinGap(Target)));
        }
        return Target;
    }
};
