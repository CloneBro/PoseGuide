@guide_app.command("score")
def guide_score(
    pose: str = typer.Option(..., "--pose", "-p", help="Target pose ID"),
    subject: Path = typer.Option(..., "--subject", "-i", exists=True, dir_okay=False, help="Subject JSON file or image path"),
    method: str = typer.Option("auto", "--method", "-m", help="Scoring method: auto (default), toy, or mediapipe"),
) -> None:
    """Score a subject against a pose."""
    try:
        if method == "toy":
            result = score_subject_toy(pose, subject)
        elif method == "mediapipe":
            result = score_subject_mediapipe(pose, subject)
        else:  # auto
            result = score_subject_against_pose(pose, subject)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(data=result)