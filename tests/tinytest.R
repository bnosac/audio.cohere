if(requireNamespace("tinytest", quietly=TRUE)){
  ## The tests which download the Cohere Transcribe 2 Nano model (912MB) only run at home or on continuous integration
  tinytest::test_package("audio.cohere", at_home = identical(Sys.getenv("TINYTEST_CI"), "yes"))
}
