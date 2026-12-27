#pragma once
#include "CoreMinimal.h"

// A retargeted walking root may float above the target soles. Classification
// must not mistake that COMMON raw height error for two airborne feet. Only an
// explicitly annotated walking phase supplies this floor reference. It uses
// uncorrected soles, never the already solved pose or a moving world anchor.
struct FReplayFootContactFrame
{
    double FloorBiasCm=0.;
    double BiasVelocityCmS=0.;
    void Update(double LeftRawGap,double RightRawGap,double DeltaSeconds,bool bEnabled,bool bWalking)
    {
        const double Previous=FloorBiasCm;
        if(!bEnabled)FloorBiasCm=0.;
        else
        {
            const double Lowest=FMath::Min(LeftRawGap,RightRawGap);
            if(bWalking&&Lowest<10.)FloorBiasCm=FMath::Clamp(Lowest-.1,0.,8.);
            else FloorBiasCm*=FMath::Exp(-12.*FMath::Clamp(DeltaSeconds,0.,.1));
        }
        BiasVelocityCmS=DeltaSeconds>1.e-6?(FloorBiasCm-Previous)/FMath::Clamp(DeltaSeconds,.001,.1):0.;
    }
    float Gap(float RawGap)const{return RawGap-static_cast<float>(FloorBiasCm);}
};
