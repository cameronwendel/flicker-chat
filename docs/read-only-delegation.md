# One read-only review

Supply a task, label and one source on standard input. Replace `MODEL` and the port with the settings of a trusted local chat server.

```sh
printf '%s' '{"task":"Identify unsupported claims","label":"excerpt","source":"Example text"}' | \
  python3 -m flicker_chat.read_only_delegate --model MODEL --port 1234 \
  --parent-budget 12000 --share 6000
```

The command delegates one fresh request. The reviewer has no tools or archive access. Flicker sends only the supplied fields and review instructions to the loopback model. The server may retain the input. Review the output before relying on it. The printed receipt includes the label, source SHA-256 and finish reason. A finish reason of `length` means the answer may be incomplete.

The child share comes from the parent budget you specify. The command counts serialized request bytes plus four units for each of 512 reserved output tokens. These units bound the request size. Actual tokens, resource use and costs can differ. Grants live in this process and are revoked after the request. This standalone preview has no persistent agent, recursive delegation, durable audit trail or unattended mode.

Press **Ctrl-C** to cancel. The command suppresses the result when it observes cancellation. A local model server may continue generating after dispatch. The transport timeout is 90 seconds.
