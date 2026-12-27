#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "HAL/IConsoleManager.h"

// Editor and in-process controls use the caller's world, including PIE.
struct FMoveAnyXCommandResult
{
    bool bSuccess;
    FString Message;
    static FMoveAnyXCommandResult OK(FString Text = {}) { return {true, MoveTemp(Text)}; }
    static FMoveAnyXCommandResult Error(FString Text) { return {false, MoveTemp(Text)}; }
};

inline IConsoleObject* RegisterMoveAnyXCommand(const TCHAR* Name, const TCHAR* Help,
    FMoveAnyXCommandResult (*Handler)(const TArray<FString>&, UWorld*))
{
    return IConsoleManager::Get().RegisterConsoleCommand(Name, Help,
        FConsoleCommandWithWorldAndArgsDelegate::CreateLambda(
            [Handler](const TArray<FString>& Args, UWorld* World)
            {
                if (!IsValid(World)) return;
                const FMoveAnyXCommandResult Reply = Handler(Args, World);
                if (!Reply.bSuccess)
                {
                    UE_LOG(LogTemp, Warning, TEXT("%s"), *Reply.Message);
                }
                else if (!Reply.Message.IsEmpty())
                {
                    UE_LOG(LogTemp, Display, TEXT("%s"), *Reply.Message);
                }
            }), ECVF_Default);
}
